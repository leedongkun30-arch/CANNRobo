"""Phase 4 Stream B: Persistent PyPTO SeedIK + 0-AI_CPU Cuboid/Goal/Best + Fused IKSolver."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
import gc
import torch

from p4b_seedik_pypto import launch_franka_seedik_pypto


@contextmanager
def install_p4b_stream_b():
    from curobo._src.solver.seed_ik.seed_ik_solver import SeedIKSolver
    from curobo._src.solver.solver_ik import IKSolver
    from curobo._src.solver.manager_goal import GoalManager, _UNSET_RELATIVE_TARGET
    from curobo._src.optim.components.best_tracker import BestTracker
    from curobo._src.geom.data.data_cuboid import CuboidData
    from curobo._src.rollout.goal_registry import GoalToolPose
    from curobo._src.state.state_joint import JointState

    orig_sik_opt = SeedIKSolver._optimize
    orig_cuboid_clear = CuboidData.clear
    orig_cuboid_load = CuboidData.load_batch
    orig_update_gb = GoalManager.update_goal_buffer
    orig_best_clear = BestTracker.clear
    orig_best_reset = BestTracker.reset
    orig_ik_solve_impl = IKSolver._solve_impl
    orig_ik_reset = getattr(IKSolver, "reset_cuda_graph", None)

    def _get_cuboid_const(cub):
        c = getattr(cub, "_p4b_consts", None)
        dev = cub.obstacle_layers.device
        if c is None or c[0].device != dev or c[0].shape != cub.obstacle_layers.shape:
            ones_layers = torch.ones(cub.obstacle_layers.shape, device=dev, dtype=torch.int32)
            zeros_enable = torch.zeros(cub.enable.shape, device=dev, dtype=cub.enable.dtype)
            ones_enable = torch.ones((cub.max_n,), device=dev, dtype=cub.enable.dtype)
            zeros_count = torch.zeros(cub.count.shape, device=dev, dtype=cub.count.dtype)
            cnt_lut = torch.arange(cub.max_n + 1, device=dev, dtype=cub.count.dtype)
            en_lut = (
                torch.arange(cub.max_n, device=dev).unsqueeze(0)
                < torch.arange(cub.max_n + 1, device=dev).unsqueeze(1)
            ).to(cub.enable.dtype)
            c = (ones_layers, zeros_enable, ones_enable, zeros_count, cnt_lut, en_lut)
            cub._p4b_consts = c
        return c

    def fast_cuboid_clear(self, env_idx=None):
        if self.obstacle_layers.device.type != "npu":
            return orig_cuboid_clear(self, env_idx=env_idx)
        ones_l, zeros_en, _, zeros_cnt, _, _ = _get_cuboid_const(self)
        layers = self.obstacle_layers.view(torch.int32)
        if env_idx is not None:
            layers[env_idx].copy_(ones_l[env_idx])
            self.enable[env_idx].copy_(zeros_en[env_idx])
            self.count[env_idx : env_idx + 1].copy_(zeros_cnt[0:1])
            self.names[env_idx] = [None] * self.max_n
        else:
            layers.copy_(ones_l)
            self.enable.copy_(zeros_en)
            self.count.copy_(zeros_cnt)
            self.names = [[None] * self.max_n for _ in range(self.num_envs)]

    def fast_cuboid_load(self, cuboids, env_idx):
        if self.obstacle_layers.device.type != "npu":
            return orig_cuboid_load(self, cuboids, env_idx)
        ones_l, zeros_en, _, _, cnt_lut, en_lut = _get_cuboid_const(self)
        from curobo._src.geom.data.data_cuboid import batch_tensor_cube, Pose, update_world_aabb, log_and_raise

        self.obstacle_layers.view(torch.int32)[env_idx].copy_(ones_l[env_idx])
        num_cuboids = len(cuboids)
        if num_cuboids > self.max_n:
            log_and_raise(f"Cannot load {num_cuboids} cuboids, max cache size is {self.max_n}")
        if num_cuboids == 0:
            self.enable[env_idx].copy_(zeros_en[env_idx])
            self.count[env_idx : env_idx + 1].copy_(cnt_lut[0:1])
            self.names[env_idx] = [None] * self.max_n
            return
        pose_batch = [c.pose for c in cuboids]
        dims_batch = [c.dims for c in cuboids]
        names_batch = [c.name for c in cuboids]
        cube_tensors = batch_tensor_cube(pose_batch, dims_batch, self.device_cfg)
        self.dims[env_idx, :num_cuboids, :3] = cube_tensors[0]
        self.inv_pose[env_idx, :num_cuboids, :7] = cube_tensors[1]
        world_obstacle_pose = Pose.from_batch_list(pose_batch, self.device_cfg)
        update_world_aabb(
            self.world_bounds[env_idx, :num_cuboids],
            -0.5 * self.dims[env_idx, :num_cuboids, :3],
            0.5 * self.dims[env_idx, :num_cuboids, :3],
            world_obstacle_pose,
        )
        self.enable[env_idx].copy_(en_lut[num_cuboids])
        self.names[env_idx] = names_batch + [None] * (self.max_n - num_cuboids)
        self.count[env_idx : env_idx + 1].copy_(cnt_lut[num_cuboids : num_cuboids + 1])

    def fast_update_goal_buffer(
        self,
        solve_state,
        goal_tool_poses=None,
        current_js=None,
        seed_goal_js=None,
        goal_js=None,
        use_implicit_goal=False,
        current_state_dt=None,
        tool_relative_transform_target=_UNSET_RELATIVE_TARGET,
    ):
        gb, upd = orig_update_gb(
            self,
            solve_state=solve_state,
            goal_tool_poses=goal_tool_poses,
            current_js=current_js,
            seed_goal_js=seed_goal_js,
            goal_js=goal_js,
            use_implicit_goal=False,
            current_state_dt=current_state_dt,
            tool_relative_transform_target=tool_relative_transform_target,
        )
        if use_implicit_goal and gb.seed_enable_implicit_goal_js is not None:
            t = gb.seed_enable_implicit_goal_js
            if t.device.type == "npu":
                ones = getattr(gb, "_p4b_ones_impl", None)
                if ones is None or ones.shape != t.shape or ones.dtype != t.dtype or ones.device != t.device:
                    ones = torch.ones(t.shape, device=t.device, dtype=t.dtype)
                    gb._p4b_ones_impl = ones
                t.copy_(ones)
            else:
                t[:] = 1
        return gb, upd

    def _get_best_consts(bt):
        c = getattr(bt, "_p4b_consts", None)
        dev = bt.cost.device
        if c is None or c[0].device != dev or c[0].shape != bt.cost.shape:
            c = (
                torch.full(bt.cost.shape, 5000000000000.0, device=dev, dtype=bt.cost.dtype),
                torch.zeros(bt.iteration.shape, device=dev, dtype=bt.iteration.dtype),
                torch.zeros(bt.current_iteration.shape, device=dev, dtype=bt.current_iteration.dtype),
                torch.zeros(bt.previous_step_direction.shape, device=dev, dtype=bt.previous_step_direction.dtype),
                torch.zeros(bt.converged.shape, device=dev, dtype=bt.converged.dtype),
            )
            bt._p4b_consts = c
        return c

    def fast_best_clear(self, mask=None):
        if self.cost.device.type != "npu":
            return orig_best_clear(self, mask=mask)
        c_cost, z_it, z_cit, z_dir, z_conv = _get_best_consts(self)
        if mask is None:
            self.cost.copy_(c_cost)
            self.iteration.copy_(z_it)
            self.current_iteration.copy_(z_cit)
            self.previous_step_direction.copy_(z_dir)
            self.converged.copy_(z_conv)
        else:
            m = mask.to(torch.bool)
            self.cost.copy_(torch.where(m, c_cost, self.cost))
            self.iteration.copy_(torch.where(m, z_it, self.iteration))
            self.current_iteration.copy_(torch.where(m, z_cit, self.current_iteration))
            self.previous_step_direction.copy_(torch.where(m.view(-1, 1, 1), z_dir, self.previous_step_direction))
            self.converged.copy_(torch.where(m, z_conv, self.converged))

    def fast_best_reset(self):
        return fast_best_clear(self, mask=None)

    def _get_sik_cache(sik):
        c = getattr(sik, "_p4b_cache", None)
        if c is not None:
            return c
        rm = sik._robot_model
        kp = rm.kinematics_config
        ec = sik.error_calculator
        dof = int(sik.dof)
        tool_frames = list(sik.tool_frames)
        lmap = list(kp.link_map.detach().cpu().reshape(-1).tolist())
        jtype = list(kp.joint_map_type.detach().cpu().reshape(-1).tolist())
        jmap = list(kp.joint_map.detach().cpu().reshape(-1).tolist())
        eligible = (
            dof == 7
            and tool_frames == ["panda_hand"]
            and lmap[:10] == [0, 0, 1, 2, 3, 4, 5, 6, 7, 8]
            and jtype[:10] == [-1, 5, 5, 5, 5, 5, 5, 5, -1, -1]
            and jmap[:10] == [-1, 0, 1, 2, 3, 4, 5, 6, -1, -1]
            and kp.fixed_transforms.shape[0] >= 10
            and int(sik.config.inner_iterations) == int(sik.config.max_iterations)
            and 1 <= int(sik.config.max_iterations) <= 16
        )
        ft_list = (
            tuple(tuple(float(x) for x in kp.fixed_transforms[i, :3, :4].reshape(-1).cpu().tolist()) for i in range(10))
            if eligible else ()
        )
        amin_list = tuple(float(x) for x in ec.action_min.detach().cpu().reshape(-1).tolist()) if eligible else ()
        amax_list = tuple(float(x) for x in ec.action_max.detach().cpu().reshape(-1).tolist()) if eligible else ()
        dev = sik.device_cfg.device
        cache = {
            "eligible": eligible,
            "ft_list": ft_list,
            "amin_list": amin_list,
            "amax_list": amax_list,
            "gp16": torch.empty((16, 3), device=dev, dtype=torch.float32) if eligible else None,
            "gq16": torch.empty((16, 4), device=dev, dtype=torch.float32) if eligible else None,
            "bufs": {},
        }
        sik._p4b_cache = cache
        return cache

    def fast_sik_optimize(self, initial_config, goal_tool_poses, success_num_seeds=1):
        c = _get_sik_cache(self)
        g_cnt = int(goal_tool_poses.num_goalset)
        if (
            not c["eligible"]
            or initial_config.device.type != "npu"
            or initial_config.dtype != torch.float32
            or initial_config.ndim != 3
            or initial_config.shape[0] != 1
            or bool(getattr(self, "_velocity_clamping_active", False))
            or g_cnt < 1
            or g_cnt > 16
            or int(self.config.max_iterations) <= 0
        ):
            return orig_sik_opt(self, initial_config, goal_tool_poses, success_num_seeds)

        b = int(initial_config.shape[1])
        self._setup_batch_size(1, b)
        nit = int(self.config.max_iterations)
        dev = initial_config.device
        buf = c["bufs"].get(b)
        if buf is None:
            buf = (
                torch.empty((1, b, 7), device=dev, dtype=torch.float32),
                torch.empty((1, b), device=dev, dtype=torch.float32),
                torch.empty((1, b), device=dev, dtype=torch.float32),
                torch.empty((1, b), device=dev, dtype=torch.bool),
            )
            c["bufs"][b] = buf
        out_q, out_pe, out_oe, out_ok = buf

        gp_in = goal_tool_poses.position.view(g_cnt, 3)
        gq_in = goal_tool_poses.quaternion.view(g_cnt, 4)
        if g_cnt == 1:
            gp_use, gq_use = gp_in, gq_in
        else:
            gp16, gq16 = c["gp16"], c["gq16"]
            gp16[:g_cnt].copy_(gp_in)
            gp16[g_cnt:].copy_(gp_in[0:1].expand(16 - g_cnt, 3))
            gq16[:g_cnt].copy_(gq_in)
            gq16[g_cnt:].copy_(gq_in[0:1].expand(16 - g_cnt, 4))
            gp_use, gq_use = gp16, gq16

        th = 8 if b >= 64 else 4
        launch_franka_seedik_pypto(
            initial_config.view(b, 7),
            gp_use,
            gq_use,
            nit,
            c["ft_list"],
            c["amin_list"],
            c["amax_list"],
            float(self.config.lambda_initial),
            float(self.config.lambda_factor),
            float(self.config.lambda_min),
            float(self.config.lambda_max),
            float(self.config.rho_min),
            float(self.config.position_tolerance),
            float(self.config.orientation_tolerance),
            float(self.config.position_weight),
            float(self.config.orientation_weight),
            float(self.config.joint_limit_weight),
            bool(self.config.joint_limit_weight > 0),
            out_q.view(b, 7),
            out_pe.view(b),
            out_oe.view(b),
            out_ok.view(b),
            threads=th,
        )
        return (out_q, out_ok, out_pe, out_oe, 1)

    def fast_ik_solve_impl(
        self,
        solve_state,
        goal_tool_poses,
        num_seeds,
        current_state=None,
        seed_config=None,
        return_seeds=1,
        run_optimizer=True,
        tool_relative_transform_target=None,
        use_specialized_result_processor=True,
    ):
        goal_tool_poses = goal_tool_poses.reorder_links(self.kinematics.tool_frames)
        if (
            not (self.config.exit_early or not run_optimizer)
            or not getattr(self.config, "use_cuda_graph", False)
            or getattr(self.config, "store_debug", False)
            or seed_config is None
            or current_state is None
            or tool_relative_transform_target is not None
            or goal_tool_poses.horizon != 1
            or current_state.position.device.type != "npu"
            or not hasattr(self.core, "_update_rollout_params_impl")
            or not hasattr(self.metrics_rollout, "_compute_metrics_from_action_impl")
        ):
            return orig_ik_solve_impl(
                self,
                solve_state=solve_state,
                goal_tool_poses=goal_tool_poses,
                num_seeds=num_seeds,
                current_state=current_state,
                seed_config=seed_config,
                return_seeds=return_seeds,
                run_optimizer=run_optimizer,
                tool_relative_transform_target=tool_relative_transform_target,
                use_specialized_result_processor=use_specialized_result_processor,
            )

        gb_cur = getattr(self.core, "_goal_buffer", None)
        if (
            self.core._solve_state != solve_state
            or gb_cur is None
            or gb_cur.current_js is None
            or gb_cur.link_goal_poses is None
            or gb_cur.link_goal_poses.num_goalset != goal_tool_poses.num_goalset
            or gb_cur.goal_js is not None
            or gb_cur.seed_goal_js is not None
            or gb_cur.tool_relative_transform_target is not None
        ):
            return orig_ik_solve_impl(
                self,
                solve_state=solve_state,
                goal_tool_poses=goal_tool_poses,
                num_seeds=num_seeds,
                current_state=current_state,
                seed_config=seed_config,
                return_seeds=return_seeds,
                run_optimizer=run_optimizer,
                tool_relative_transform_target=tool_relative_transform_target,
                use_specialized_result_processor=use_specialized_result_processor,
            )

        has_vel = current_state.velocity is not None
        has_acc = current_state.acceleration is not None
        has_jrk = current_state.jerk is not None
        dt_shape = tuple(current_state.dt.shape) if current_state.dt is not None else None
        key = (
            int(solve_state.batch_size),
            int(num_seeds),
            int(return_seeds),
            int(goal_tool_poses.num_goalset),
            tuple(goal_tool_poses.tool_frames),
            bool(use_specialized_result_processor),
            has_vel,
            has_acc,
            has_jrk,
            dt_shape,
            tuple(seed_config.shape),
        )
        cache = getattr(self, "_p4b_ik_eval_graphs", None)
        if cache is None:
            cache = {}
            self._p4b_ik_eval_graphs = cache

        entry = cache.get(key)
        if entry is None:
            dev = current_state.position.device
            in_gp = goal_tool_poses.position.clone()
            in_gq = goal_tool_poses.quaternion.clone()
            gtp_buf = GoalToolPose(
                tool_frames=goal_tool_poses.tool_frames, position=in_gp, quaternion=in_gq
            )
            in_cur_pos = current_state.position.clone()
            in_cur_vel = current_state.velocity.clone() if has_vel else None
            in_cur_acc = current_state.acceleration.clone() if has_acc else None
            in_cur_jrk = current_state.jerk.clone() if has_jrk else None
            if dt_shape is not None:
                in_cur_dt = current_state.dt.clone()
                cur_dt_buf = in_cur_dt
            elif self.config.optimization_dt is not None:
                in_cur_dt = None
                cur_dt_buf = torch.full(
                    (current_state.position.shape[0],),
                    self.config.optimization_dt,
                    device=dev,
                    dtype=current_state.position.dtype,
                )
            else:
                in_cur_dt = None
                cur_dt_buf = None
            cur_js_buf = JointState(
                position=in_cur_pos,
                velocity=in_cur_vel,
                acceleration=in_cur_acc,
                jerk=in_cur_jrk,
                dt=cur_dt_buf,
                joint_names=current_state.joint_names,
            )
            in_seed = seed_config.clone()
            bs = int(solve_state.batch_size)

            def _eval_body():
                gb, _ = self.core.prepare_goal_buffer(
                    solve_state=solve_state,
                    goal_tool_poses=gtp_buf,
                    current_state=cur_js_buf,
                    tool_relative_transform_target=None,
                )
                c_seed = self.prepare_action_seeds(bs, num_seeds, seed_config=in_seed)
                self.core._update_rollout_params_impl(gb, (True, False, False))
                m_res = self.metrics_rollout._compute_metrics_from_action_impl(c_seed)
                ik_res = self._get_result(
                    c_seed,
                    m_res,
                    num_seeds,
                    return_seeds,
                    use_specialized_result_processor=use_specialized_result_processor,
                )
                self._compute_solution_velocity(ik_res, cur_js_buf, return_seeds)
                nz_t = torch.count_nonzero(ik_res.success)
                return ik_res, nz_t

            gc.collect()
            torch.npu.synchronize(dev)
            cur_s = torch.npu.current_stream(dev)
            cap_s = torch.npu.Stream(device=dev)
            cap_s.wait_stream(cur_s)
            from v2_host_accel import npu_graph_capture_guard
            with torch.npu.stream(cap_s):
                with torch.no_grad(), npu_graph_capture_guard():
                    for _ in range(2):
                        _eval_body()
            cur_s.wait_stream(cap_s)
            torch.npu.synchronize(dev)
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, stream=cap_s):
                with torch.no_grad(), npu_graph_capture_guard():
                    ik_res_out, nz_out = _eval_body()
            cur_s.wait_stream(cap_s)
            torch.npu.synchronize(dev)
            g.replay()
            entry = (g, in_gp, in_gq, in_cur_pos, in_cur_vel, in_cur_acc, in_cur_jrk, in_cur_dt, in_seed, ik_res_out, nz_out)
            cache[key] = entry
        else:
            g, in_gp, in_gq, in_cur_pos, in_cur_vel, in_cur_acc, in_cur_jrk, in_cur_dt, in_seed, ik_res_out, nz_out = entry
            in_gp.copy_(goal_tool_poses.position)
            in_gq.copy_(goal_tool_poses.quaternion)
            in_cur_pos.copy_(current_state.position)
            if in_cur_vel is not None:
                in_cur_vel.copy_(current_state.velocity)
            if in_cur_acc is not None:
                in_cur_acc.copy_(current_state.acceleration)
            if in_cur_jrk is not None:
                in_cur_jrk.copy_(current_state.jerk)
            if in_cur_dt is not None:
                in_cur_dt.copy_(current_state.dt)
            in_seed.copy_(seed_config)
            g.replay()

        ik_res_out.solve_time = 0.0
        ik_res_out.total_time = 0.0
        if not run_optimizer:
            return ik_res_out
        if float(nz_out.item()) / float(ik_res_out.success.shape[0]) >= float(self.config.exit_early_batch_success_threshold):
            return ik_res_out

        return orig_ik_solve_impl(
            self,
            solve_state=solve_state,
            goal_tool_poses=goal_tool_poses,
            num_seeds=num_seeds,
            current_state=current_state,
            seed_config=seed_config,
            return_seeds=return_seeds,
            run_optimizer=run_optimizer,
            tool_relative_transform_target=tool_relative_transform_target,
            use_specialized_result_processor=use_specialized_result_processor,
        )

    def fast_ik_reset(self):
        d = getattr(self, "_p4b_ik_eval_graphs", None)
        if d is not None:
            d.clear()
        if orig_ik_reset is not None:
            return orig_ik_reset(self)

    with ExitStack() as stack:
        stack.enter_context(patch.object(SeedIKSolver, "_optimize", fast_sik_optimize))
        stack.enter_context(patch.object(CuboidData, "clear", fast_cuboid_clear))
        stack.enter_context(patch.object(CuboidData, "load_batch", fast_cuboid_load))
        stack.enter_context(patch.object(GoalManager, "update_goal_buffer", fast_update_goal_buffer))
        stack.enter_context(patch.object(BestTracker, "clear", fast_best_clear))
        stack.enter_context(patch.object(BestTracker, "reset", fast_best_reset))
        stack.enter_context(patch.object(IKSolver, "_solve_impl", fast_ik_solve_impl))
        if orig_ik_reset is not None:
            stack.enter_context(patch.object(IKSolver, "reset_cuda_graph", fast_ik_reset))
        yield
