"""H2 uses H1's frozen goal construction, timing guard and independent validator."""
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import baseline as h
import numpy as np

HERE = Path(__file__).parent.resolve()
h.OUT = HERE/'results'
h.OUT.mkdir(exist_ok=True)
h.PHYSICAL = 1
original_fingerprint = h.fingerprint()
h.fingerprint = lambda: hashlib.sha256(original_fingerprint.encode()+Path(__file__).read_bytes()).hexdigest()
make_stock = h.make_solver
base_suite = h.Suite


def make_solver(stack,cfg,data,plan,batch,rnea):
    import functools, triton_v2_kinematics as fk
    from fk_adapter import chain_generator
    stack.enter_context(patch.object(fk,'_make_chunked_v2_fk_chains',
        functools.partial(chain_generator(fk),chunk_size=4)))
    from p6a_cpp_patch import install_p6a_cpp
    if not plan:
        from routes import build_checker
        from curobo._src.solver.solver_ik_cfg import IKSolverCfg
        create=IKSolverCfg.create
        def adjust(*args,**kw):
            kw["override_iters_for_multi_link_ik"]=80 if batch==1 else 160
            return create(*args,**kw)
        stack.enter_context(patch.object(IKSolverCfg,"create",staticmethod(adjust)))
    stats = stack.enter_context(install_p6a_cpp(enable_trajopt_cpp=plan, min_refinement_steps=int(plan)))
    # Static URDF/YAML transforms are host-only. Avoid a Warp JIT at load.
    from curobo._src.types.pose import Pose
    from scipy.spatial.transform import Rotation
    def affine(pose):
        q=h.host(pose.quaternion)
        rot=Rotation.from_quat(np.roll(q,-1,axis=-1).reshape(-1,4)).as_matrix()
        return np.concatenate((rot,h.host(pose.position).reshape(-1,3,1)),axis=-1).astype(np.float32)
    with patch.object(Pose,'get_numpy_affine_matrix',affine):
        s = make_stock(stack,cfg,data,plan,batch,rnea)
    s.h2_stats=stats
    if not plan:
        s.h2_select=build_checker(h.Checker(h.ROOT,data['dof']))
        stats['ranked_lanes']=0
        stats['alternate_lanes']=0
        if batch>1:
            # The stock exit test divides seed successes by requests. Do not
            # let one request's multiple good seeds hide other unsolved lanes.
            s.config.exit_early_batch_success_threshold=float(s.config.num_seeds)

    if plan:
        from envelope import install as margin,wrap_periodic
        # Keep the original solver's limit scales, sampling interval and buffer.
        # Allow the timing optimizer more iterations to improve its feasible minimum.
        from curobo._src.solver import solver_timeopt
        timing_cfg=solver_timeopt.TrajectoryTimeOptCfg
        def refine(**kw):
            kw.setdefault('max_iterations',16)
            return timing_cfg(**kw)
        checker=h.Checker(h.ROOT,data['dof'])
        stack.enter_context(patch.object(solver_timeopt,'TrajectoryTimeOptCfg',refine))
        margin(s,h,stack,stats,cap=.001)
        wrap_periodic(s,checker,stack)
        import v2fast_npu_native as native
        ts=s.trajopt_solver
        ts.config.initial_check_interval=int(ts.optimizer.optimizers[-1]._core.config.inner_iters)
        # The ranking graph binds its first trajectory by address. Other
        # TimeOpt variants own different output pools for the same shape.
        rp=ts._result_processor
        finalize=rp._finalize_with_cuda_graph
        stats['trajectory_refreshes']=0
        def refresh(trajectory,*args,**kw):
            bound=rp._bound_interpolated_trajectory
            if rp._finalize_graph is not None and bound.position.data_ptr()!=trajectory.position.data_ptr():
                for name in ('position','velocity','acceleration','jerk','dt'):
                    dst,src=getattr(bound,name),getattr(trajectory,name)
                    if dst is not None:
                        h.require(src is not None and dst.shape==src.shape,'TimeOpt output drift '+name)
                        dst.copy_(src)
                stats['trajectory_refreshes']+=1
            return finalize(trajectory,*args,**kw)
        stack.enter_context(patch.object(rp,'_finalize_with_cuda_graph',refresh))
        print("H2_INTERVAL",ts.config.initial_check_interval,flush=True)
        if rnea==h.TORCH_RNEA:
            from rnea import install
            install(stack,'vec')
        stack.enter_context(native.install_v2fast_npu_native(
            s.trajopt_solver,planner=s,enable_analytic_linfit=False,
            enable_rrt_accel=False,self_coll_ktop_cap=None,opt_activation_add_m=0.,
            finetune_attempts=0,lazy_finetune=False))
    return s


class Suite(base_suite):
    def __init__(self,stack,name,rnea):
        super().__init__(stack,name,rnea)
        self.env['h2']=self.solver.h2_stats
        print('H2_WARM',self.env['h2'],flush=True)

    def prepare(self,i,direct=False):
        if self.plan:
            return super().prepare(i,direct)
        s=self.solver
        call,q=super().prepare(i,direct)
        solve=s.solve_pose
        def ranked(*args,**kwargs):
            # Keep the optimizer seed budget unchanged. Try additional ranked
            # solutions only for lanes whose first choice fails geometry.
            r=solve(*args,**kwargs,return_seeds=s.config.num_seeds)
            valid=h.host(r.success).reshape(self.batch,-1).astype(bool)
            states=h.host(r.solution).reshape(self.batch,valid.shape[1],-1)
            selected=s.h2_select(states,valid)
            remaining=selected<0
            s.h2_stats['ranked_lanes']+=self.batch
            s.h2_stats['alternate_lanes']+=int((selected>0).sum())
            selected[remaining]=0
            result={'success':h.torch.from_numpy(~remaining)}
            for key in ('solution','position_error','rotation_error'):
                a=getattr(r,key,None)
                if a is not None:
                    x=h.host(a).reshape(self.batch,valid.shape[1],-1)
                    result[key]=h.torch.from_numpy(x[np.arange(self.batch),selected])
            return SimpleNamespace(**result)
        def run():
            with patch.object(s,'solve_pose',ranked):
                return call()
        return run,q

    def run(self,*args,**kw):
        result=super().run(*args,**kw)
        print('H2_STATS',self.solver.h2_stats['trajopt_cpp_calls'],flush=True)
        return result


h.make_solver=make_solver
h.Suite=Suite
if __name__=='__main__':
    arg=sys.argv[1]
    sys.exit(h.main(arg,h.TORCH_RNEA if arg=='plan49' else None))
