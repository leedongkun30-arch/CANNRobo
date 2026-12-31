"""H1 single-process worker. One solver shape per process, always NPUGraph."""
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import types
from unittest.mock import patch

import numpy as np
import yaml
from baseline_utils import CATEGORIES, Checker, annotate, parse_profile, save, summary, totals
from freeze import sha

ROOT=Path('/workspace')
OUT=ROOT/'out'
SRC=ROOT/'shared/curobo_patched'
PHYSICAL=int(os.environ.get('NPU_ID', '0'))
DEVICE_MODEL=os.environ.get('ASCEND_DEVICE_MODEL', 'Ascend950PR')
SUITES={'ik_single':(29,16,1),'ik_batch':(29,5,16),'plan29':(29,32,1),'plan49':(49,24,1)}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


CHUNK2='triton_chunk2'
TORCH_RNEA='torch_fp32'
STOCK='triton_chunk6'
RNEA_COMPILE_FAILED=86


def install_small_rnea(stack,module):
    # Both the rollout adapter and TimeOpt import the same TritonRnea class.
    # Change its generator only in this worker. chunk_size is part of its key.
    original=module._make_chunked_v2_rnea_fwd_kernels
    def generate(parents,kinds,joints,fixed_np,offset_np,n_dof,chunk_size=12):
        if n_dof==49:
            chunk_size=2
            print('H1_RNEA_CODEGEN',n_dof,'links',len(parents),'chunk',chunk_size,flush=True)
        return original(parents,kinds,joints,fixed_np,offset_np,n_dof,chunk_size=chunk_size)
    stack.enter_context(patch.object(module,'_make_chunked_v2_rnea_fwd_kernels',generate))


def setup(stack,rnea):
    global torch, JointState
    for key in ('ASCEND_RT_VISIBLE_DEVICES','ASCEND_VISIBLE_DEVICES','NPU_VISIBLE_DEVICES'):
        require(os.environ.get(key)==str(PHYSICAL),key)
    import torch
    import torch_npu
    require(torch.npu.device_count()==1 and torch.npu.current_device()==0,f'NPU {PHYSICAL} mapping failed')
    torch.npu.set_device(0)
    torch.npu.synchronize()
    require(torch.npu.get_device_name(0).startswith(DEVICE_MODEL),'Unexpected NPU model: '+torch.npu.get_device_name(0))
    print('H1_MAPPING_OK', 'physical='+os.environ['ASCEND_RT_VISIBLE_DEVICES'], 'logical=0',
          torch.npu.get_device_name(0),flush=True)
    if importlib.util.find_spec('triton') is None:
        raise RuntimeError('H1_TRITON_MISSING: stock G1 NPUGraph adapter requires Triton-Ascend')
    import triton
    import triton.language
    print('H1_BACKEND',torch.npu.get_device_name(0),triton.__file__,flush=True)
    # The native static-graph import compatibility layer is for type imports only.
    if importlib.util.find_spec('cuda') is None:
        for mod in ('cuda','cuda.core','cuda.bindings','cuda.bindings.runtime','cuda.bindings.driver'):
            m=types.ModuleType(mod)
            m.__path__=[]
            sys.modules[mod]=m
            if '.' in mod:
                parent,attr=mod.rsplit('.',1)
                setattr(sys.modules[parent],attr,m)
        class NoCuda:
            def __init__(self,*a,**kw):
                raise RuntimeError('Unexpected CUDA execution in Ascend benchmark')
        for name in ('LaunchConfig','Device','Program','ProgramOptions','ObjectCode','Stream','launch'):
            setattr(sys.modules['cuda.core'],name,NoCuda)
    import bench_humanoid_g1 as bench
    device,sync,_,hooks=bench.setup_backend('npu',True,False,stack)
    require('cached_bspline_boundary' in hooks,'B-spline hook unavailable')
    from curobo._src.state.state_joint import JointState
    from curobo._src.types.device_cfg import DeviceCfg
    from curobo._src.util.cuda_graph_util import GraphExecutor
    from run_v2fast_stepwise import (install_s1_collision,install_s2_bspline_v090,
        install_s2_kinematics,install_s3_rnea_v090,install_s3_costs_v090,
        install_s4_npu_graph_and_lbfgs_v090,install_wave3a_host_accel,install_v2fast_fitter)
    if rnea==CHUNK2:
        import triton_v2_rnea
        install_small_rnea(stack,triton_v2_rnea)
    # The stock Torch rollout and TimeOpt torque paths remain inside NPUGraph.
    torque=install_s3_rnea_v090() if rnea!=TORCH_RNEA else contextlib.nullcontext()
    for cm in (install_s1_collision(enable_batch_world=True),install_s2_bspline_v090(),
               install_s2_kinematics(),torque,install_s3_costs_v090(),
               install_s4_npu_graph_and_lbfgs_v090(enable_graph=True,enable_triton_lbfgs=True),
               install_wave3a_host_accel(),
               install_v2fast_fitter(checkout=SRC,kit=ROOT/'p9_b/work',enable_graph=True)):
        stack.enter_context(cm)
    random.seed(2)
    np.random.seed(2)
    torch.manual_seed(2)
    cfg=DeviceCfg(device=device)
    require(cfg.dtype==torch.float32 and not torch.npu.matmul.allow_hf32,'FP32 required')
    print('H1_HOOKS_OK',flush=True)
    return cfg,sync,GraphGuard(stack,GraphExecutor),dict(
        device=torch.npu.get_device_name(0),physical=PHYSICAL,logical=0,torch=torch.__version__,
        torch_npu=torch_npu.__version__,triton=getattr(triton,'__version__','unknown'),
        dtype='FP32',hf32=False,graph='NPUGraph',manifest_sha256=sha(ROOT/'manifest.json'))


class GraphGuard:
    def __init__(self,stack,executor):
        self.active=False
        self.total=dict(captures=0,replays=0,fallbacks=0)
        def watch(cls,name,key):
            original=getattr(cls,name)
            def run(obj,*a,**kw):
                self.total[key]+=1
                if self.active and key!='replays':
                    raise RuntimeError(f'H1_GRAPH_STOP timed {name} {getattr(obj,"_capture_fn",None)}')
                return original(obj,*a,**kw)
            stack.enter_context(patch.object(cls,name,run))
        watch(torch.npu.NPUGraph,'capture_begin','captures')
        watch(torch.npu.NPUGraph,'replay','replays')
        watch(executor,'_execute_direct','fallbacks')

    def measure(self,fn,sync):
        sync()
        prev=self.total.copy()
        self.active=True
        try:
            t=time.perf_counter_ns()
            result=fn()
            sync()
            wall=(time.perf_counter_ns()-t)/1e6
        finally:
            self.active=False
        delta={k:self.total[k]-prev[k] for k in prev}
        require(delta['replays']>0 and not delta['captures'] and not delta['fallbacks'],f'H1_GRAPH_STOP {delta}')
        return result,wall,delta


def make_solver(stack,cfg,data,plan,batch,rnea):
    import bench_humanoid_g1 as bench
    robot=yaml.safe_load((SRC/'curobo/content/configs/robot'/data['robot']).read_bytes())
    robot['kinematics']['lock_joints']=data['lock_joints'] or None
    if plan:
        from curobo.motion_planner import MotionPlanner,MotionPlannerCfg
        from v2_stage1_stage2 import optimize_v2_prm_and_ik
        from triton_v2fast_timeopt import install_v2fast_timeopt
        options=MotionPlannerCfg.create(robot=robot,scene_model=data['scene'],device_cfg=cfg,
            num_ik_seeds=16,num_trajopt_seeds=4,use_cuda_graph=True,enable_timeopt=True,
            fit_graph_seed_to_bspline=True)
        solver=MotionPlanner(options)
        optimize_v2_prm_and_ik(solver)
        stack.enter_context(install_v2fast_timeopt(solver.trajopt_solver,scale=.95,
            enable_triton_band=True,enable_triton_sparse=True,enable_triton_rnea=rnea!=TORCH_RNEA,enable_graph=True))
        require(options.ik_solver_config.use_cuda_graph and options.trajopt_solver_config.use_cuda_graph,
                'Planner graph disabled')
        require(options.always_run_trajopt and options.enable_trajopt,'Unexpected planner defaults')
    else:
        from curobo._src.solver.solver_ik_cfg import IKSolverCfg
        create=IKSolverCfg.create
        def create_g1(**kw):
            return create(**dict(kw,robot=robot))
        with patch.object(IKSolverCfg,'create',staticmethod(create_g1)):
            solver=bench.build_ik_solver(cfg,batch,True,16)
        require(solver.config.use_cuda_graph,'IK graph disabled')
    kin=solver.kinematics
    print('H1_RUNTIME',kin.get_dof(),kin.total_spheres,list(kin.tool_frames),flush=True)
    require(kin.get_dof()==data['dof'] and list(kin.joint_names)==data['joint_names'],
            f'Joint order mismatch {list(kin.joint_names)} vs {data["joint_names"]}')
    require(list(kin.tool_frames)==data['tool_frames'] and kin.total_spheres==data['total_spheres'],
            'Unexpected tool or collision model')
    return solver


def host(x):
    a=x.detach().cpu().numpy()
    require(np.isfinite(a).all(),'Nonfinite solver output')
    return a.copy()


def rnea_parity_metrics(actual,expected,backend,joints):
    """Apply the Step 3 Torch RNEA exception independently to each state and joint."""
    require(actual.dtype==expected.dtype==np.float32 and actual.shape==expected.shape
            and actual.ndim==2 and actual.size>0 and actual.shape[1]==len(joints),
            'RNEA FP32 reference layout mismatch')
    require(np.isfinite(actual).all() and np.isfinite(expected).all(),'Nonfinite RNEA output')
    # Compare the two FP32 values without rounding their difference back to FP32.
    ref=expected.astype(np.float64)
    error=np.abs(actual.astype(np.float64)-ref)
    atol,cap,rtol=1e-4,1e-3,1e-5
    strict=error<atol
    accepted=strict.copy()
    if backend==TORCH_RNEA:
        accepted |= (error<cap) & (error<rtol*np.abs(ref))

    def rank(x):
        # Signed count of representable FP32 steps from zero, merging +/-0.
        bits=int(x.view(np.uint32))
        return -(bits & 0x7fffffff) if bits & 0x80000000 else bits

    def detail(index):
        i,j=map(int,index)
        cpu,npu=expected[i,j],actual[i,j]
        return dict(state=i,joint_index=j,joint=joints[j],cpu=float(cpu),npu=float(npu),
                    abs_error=float(error[i,j]),rel_error=float(error[i,j]/abs(ref[i,j])) if cpu!=0 else None,
                    ulp_distance=abs(rank(cpu)-rank(npu)))

    worst=detail(np.unravel_index(error.argmax(),error.shape))
    failed=np.argwhere(~accepted)
    return dict(max_abs_error=worst['abs_error'],worst_abs=worst,
                strict_abs_passed=bool(strict.all()),strict_abs_limit=atol,
                relative_exception=dict(abs_cap=cap,rel_limit=rtol) if backend==TORCH_RNEA else None,
                accepted_by_relative=int(np.count_nonzero(accepted & ~strict)),
                failed_components=len(failed),first_failure=detail(failed[0]) if len(failed) else None,
                passed=not len(failed))


def check_rnea49(solver,data,backend,guard,sync):
    """Compare graph replay with the packaged CPU FP32 recursion before timing."""
    from curobo._src.robot.dynamics.torch_rnea_forward import TorchRneaForward
    from curobo._src.util.cuda_graph_util import GraphExecutor
    model=solver.kinematics.config.kinematics_config
    dev=model.fixed_transforms.device
    dynamics=solver.trajopt_solver.transition_model.robot_dynamics
    gravity=tuple(dynamics.config.gravity) if dynamics is not None else (0.,0.,-9.81)
    reference=TorchRneaForward(model,torch.device('cpu'),gravity)
    if backend==CHUNK2:
        from triton_v2_rnea import TritonRnea
        torque=TritonRnea(model,reference.world_acceleration.to(dev))
        require(torque._chunked_fwd is not None,'Expected chunked RNEA')
    else:
        torque=TorchRneaForward(model,dev,gravity)
    executor=GraphExecutor(capture_fn=torque.__call__,device=dev,use_cuda_graph=True,clone_outputs=False)
    q=torch.tensor(data['plan_start_q']+data['plan_goal_q'],dtype=torch.float32,device='cpu')
    # Deterministic nonzero derivatives for this diagnostic only.
    inputs=(q,0.1*q,-0.05*q)
    expected=host(reference(*inputs))
    device_inputs=tuple(v.to(dev) for v in inputs)
    executor.warmup(*device_inputs)
    result,_,counts=guard.measure(lambda:executor(*device_inputs),sync)
    require(result.shape==q.shape and result.dtype==torch.float32,'RNEA layout mismatch')
    check=dict(reference='CPU TorchRneaForward FP32',states=len(q),graph=counts,
               **rnea_parity_metrics(host(result),expected,backend,data['joint_names']))
    require(check['passed'],f'RNEA FP32 parity failure: {backend} {check}')
    print('H1_RNEA_PARITY_OK',backend,check,flush=True)
    return check


def warm_seed_graphs(solver,cfg,data,guard,sync):
    from curobo._src.motion import motion_planner as mp

    fitter=solver.graph_seed_fitter
    traj=solver.trajopt_solver
    lanes,dof=traj.config.num_seeds,data['dof']
    horizon=fitter.config.rollout_horizon
    cache=fitter._preparation_executors
    require(not cache and fitter._executor._use_cuda_graph,'Expected fresh native static-graph fitter')
    require(lanes==fitter.config.num_lanes and horizon==traj.horizon,'Seed layout mismatch')
    # AscendMotion-Cert+ enables the inner NPUGraph but its portable config forbids the
    # CUDA flag. Request graph capture for the outer preparation only. The
    # planner keeps its original fitter, kernels and layout-keyed cache.
    capture=types.SimpleNamespace(
        config=types.SimpleNamespace(use_cuda_graph=True,rollout_horizon=horizon),
        fit=fitter.fit,_preparation_executors=cache)
    checks={}
    for route in ('linear','prm'):
        for i in range(2):
            start=JointState.from_position(cfg.to_device([data['plan_start_q'][i]]),
                                           joint_names=solver.kinematics.joint_names)
            goals=cfg.to_device(data['plan_goal_q'][i:i+lanes]).reshape(1,lanes,dof)
            dense=mp._linear_seed_trajectories(start,goals,horizon).reshape(lanes,horizon,dof)
            waypoints=mask=None
            target=dense
            if route=='prm':
                waypoints=dense.clone()
                mid=horizon//2
                waypoints[:,mid,:]=dense[:,mid-1,:]
                mask=torch.tensor([(j+i)%2==0 for j in range(lanes)],device=goals.device,dtype=torch.bool)
                target=torch.where(mask.reshape(lanes,1,1),waypoints,dense)
            # The standalone packed NPUGraph and preparation graphs borrow
            # the same output storage. Snapshot before replay overwrites it.
            ref=host(fitter.fit(target,mp.repeat_joint_state_seeds(start,lanes),
                                goals.reshape(lanes,dof)))
            args=(start,goals,waypoints,mask,traj.action_horizon)
            if i==0:
                mp._prepare_seed_trajectories(*args,capture)
                sync()
            # Replay via the real fitter, including a change of input values.
            result,_,counts=guard.measure(lambda:mp._prepare_seed_trajectories(*args,fitter),sync)
            require(result.dtype==torch.float32 and result.shape==(1,lanes,traj.action_horizon,dof),
                    'Unexpected seed graph output')
            err=float(np.max(abs(host(result)[0]-ref)))
            require(err<1e-4,f'Seed graph parity failure: {route} {err}')
            checks.setdefault(route,[]).append(dict(max_abs_error=err,graph=counts))
    require(len(cache)==2 and all(e._use_cuda_graph and e.is_initialized and
            isinstance(e._graph,torch.npu.NPUGraph) for e in cache.values()),'Seed capture incomplete')
    print('H1_SEED_GRAPH_OK',dof,checks,flush=True)
    return checks


def warm_planner(solver,cfg,data):
    # Stock PRM warmup slices a rejection-sampled pool that can be too short
    # for equal-sized start and goal batches. Only replace its untimed queries.
    prm=solver.graph_planner
    require(prm is not None and prm.action_dim==data['dof'],'Unexpected PRM configuration')
    batches=[]

    def warm_prm(num_warmup_iterations,max_batch_size):
        size=max_batch_size
        require(size==solver.trajopt_solver.config.num_seeds and size>0,'Unexpected PRM batch')
        for i in range(num_warmup_iterations):
            begin=i*size
            start,goal=(cfg.to_device(np.asarray(data[key][begin:begin+size],dtype=np.float32))
                        for key in ('plan_start_q','plan_goal_q'))
            require(start.shape==goal.shape==(size,prm.action_dim),'Incomplete frozen PRM batch')
            prm.find_path(x_start=start,x_goal=goal)
            prm.reset_buffer()
            batches.append(size)
        prm.reset_seed()

    with patch.object(prm,'warmup',warm_prm):
        solver.warmup(enable_graph=True,num_warmup_iterations=2)
    require(len(batches)==2,'Missing PRM warmup calls')
    print('H1_PRM_WARM_OK',data['dof'],batches,flush=True)
    return dict(source='frozen start/goal pairs in order',batch_sizes=batches)


class Suite:
    def __init__(self,stack,name,rnea):
        self.name=name
        self.plan=name.startswith('plan')
        self.dim,self.count,self.batch=SUITES[name]
        path=ROOT/'tasks'/('g1_29dof_tasks_32.json' if self.dim==29 else 'g1_49dof_tasks_24.json')
        self.data=data=json.loads(path.read_bytes())
        self.check=Checker(ROOT,self.dim)
        require(all(data[k]==v for k,v in self.check.meta.items()),'Frozen contract mismatch')
        require(rnea in ((CHUNK2,TORCH_RNEA) if self.dim==49 else (STOCK,)),'Invalid RNEA backend')
        print('H1_RNEA_BACKEND',name,rnea,flush=True)
        self.cfg,self.sync,self.guard,self.env=setup(stack,rnea)
        self.env.update(tasks_sha256=sha(path),dof=self.dim,tools=data['tool_frames'],
                        lock_joints=data['lock_joints'],spheres=data['total_spheres'],rnea=rnea)
        self.solver=s=make_solver(stack,self.cfg,data,self.plan,self.batch,rnea)
        if self.dim==49:
            self.env['rnea_parity']=check_rnea49(s,data,rnea,self.guard,self.sync)
        self.calls=dict(direct=0,trajopt=0)
        if self.plan:
            def track(method,key):
                orig=getattr(s.trajopt_solver,method)
                def wrapper(*a,**kw):
                    self.calls[key]+=1
                    return orig(*a,**kw)
                stack.enter_context(patch.object(s.trajopt_solver,method,wrapper))
            track('solve_pose','trajopt')
            track('evaluate_pose_seed','direct')
            self.env['seed_graphs']=warm_seed_graphs(s,self.cfg,data,self.guard,self.sync)
            self.env['prm_warmup']=warm_planner(s,self.cfg,data)
        else:
            s.config.exit_early=False
        for iteration in range(2 if self.plan else 3):
            fn,_=self.prepare(0)
            if self.plan and iteration==1:
                _,_,counts=self.guard.measure(fn,self.sync)
                self.env['plan_replay_check']=counts
                print('H1_PLAN_REPLAY_OK',name,counts,flush=True)
            else:
                fn()
                self.sync()
        if not self.plan:
            s.config.exit_early=True
        require(self.guard.total['captures'] and self.guard.total['replays'],'No warmup capture/replay')
        print('H1_WARM',name,self.guard.total,flush=True)

    def prepare(self,i,direct=False):
        s=self.solver
        s.reset_seed()
        if self.plan:
            target=[self.data['plan_goal_q'][i]]
        elif self.batch==1:
            target=[self.data['ik_single_q'][i]]
        else:
            target=self.data['ik_batch_q'][i]
        q=np.asarray(target,dtype=np.float32)
        require(q.shape==(self.batch,self.dim),'Unexpected frozen batch shape')
        state=JointState.from_position(self.cfg.to_device(q))
        poses=s.kinematics.compute_kinematics(state).tool_poses
        require(list(poses.tool_frames)==self.data['tool_frames'],'FK tool order mismatch')
        xyz=host(poses.position).reshape(self.batch,4,3)
        wxyz=host(poses.quaternion).reshape(self.batch,4,4)
        frames=self.check.frames(q.astype(np.float64))
        expected=np.stack([frames[t][1] for t in self.data['tool_frames']],axis=1)
        err=float(np.max(abs(xyz-expected)))
        w,x,y,z=np.moveaxis(wxyz,-1,0)
        matrices=np.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                           2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                           2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],axis=-1)
        ref=np.stack([frames[t][0] for t in self.data['tool_frames']],axis=1)
        err=max(err,float(np.max(abs(matrices.reshape(ref.shape)-ref))))
        require(err<1e-4,f'FK parity failure: {err} at {i}')
        self.env['max_fk_abs_error']=max(err,self.env.get('max_fk_abs_error',0))
        goal=poses.as_goal()
        if self.plan:
            start=JointState.from_position(self.cfg.to_device([self.data['plan_start_q'][i]]),
                                            joint_names=s.kinematics.joint_names)
            return lambda:s.plan_pose(goal,start,max_attempts=1 if direct else 5,enable_graph_attempt=2),q
        return lambda:s.solve_pose(goal_tool_poses=goal,seed_config=None),q

    def run(self,i,direct=False,trace=None):
        fn,q=self.prepare(i,direct)
        before=self.calls.copy()
        if trace is not None:
            from torch_npu import profiler as p
            cfg=p._ExperimentalConfig(profiler_level=p.ProfilerLevel.Level1,export_type=[p.ExportType.Text])
            with p.profile(activities=[p.ProfilerActivity.CPU,p.ProfilerActivity.NPU],
                           on_trace_ready=p.tensorboard_trace_handler(str(trace)),
                           record_shapes=False,with_stack=False,experimental_config=cfg):
                res,wall,graph=self.guard.measure(fn,self.sync)
        else:
            res,wall,graph=self.guard.measure(fn,self.sync)
        row=self.record(i,res,q,wall,graph,before)
        if trace is not None:
            row['profile']=parse_profile(trace,wall)
        return row


    def active_path(self,js,row,read):
        """The result processor can restore locked coordinates in model order."""
        position=getattr(js,'position',None)
        if position is None:
            row['trajectory_error']='missing_interpolated_plan'
            return None
        shape=list(position.shape)
        row['trajectory_shape']=shape
        if len(shape)<2 or any(n!=1 for n in shape[:-2]) or shape[-2]<2:
            row['trajectory_error']='invalid_trajectory_shape'
            return None
        active=self.data['joint_names']
        locks=self.data.get('lock_joints') or {}
        names=getattr(js,'joint_names',None)
        if names is None:
            names=(active if shape[-1]==self.dim else
                   getattr(self.solver.kinematics,'all_articulated_joint_names',None))
        names=list(names) if names is not None else []
        if (len(names)!=shape[-1] or len(set(names))!=len(names) or
                set(names) not in (set(active),set(active)|set(locks))):
            row.update(trajectory_error='unexpected_joint_layout',returned_joint_names=names)
            return None
        raw=read('position',position).reshape(shape[-2:])
        row['locked_joint_samples']=[]
        if len(names)>self.dim:
            fixed=raw[:,[names.index(k) for k in locks]]
            drift=np.isfinite(fixed) & (abs(fixed-np.asarray(list(locks.values())))>=1e-4)
            row['locked_joint_samples']=np.flatnonzero(drift.any(axis=1)).tolist()
        row['trajectory_layout']='full' if len(names)>self.dim else 'active'
        if row['idx']==0:
            print('H1_PLAN_LAYOUT',self.name,shape,row['trajectory_layout'],'active',self.dim,flush=True)
        return raw[:,[names.index(k) for k in active]],set(np.flatnonzero(~np.isfinite(raw).all(axis=1)))

    def record(self,i,res,q,wall,graph,before):
        row=dict(idx=i,plan_ms=wall,graph=graph,solutions=[],nonfinite_fields={})

        def read(key,tensor):
            a=tensor.detach().cpu().numpy().copy()
            finite=np.isfinite(a)
            if not finite.all():
                # Scalar diagnostics that cannot be attributed to a lane affect the call.
                lanes=(~finite.reshape(self.batch,-1).all(axis=1) if a.size % self.batch == 0
                       else np.ones(self.batch,bool))
                row['nonfinite_fields'][key]=np.flatnonzero(lanes).tolist()
            return a

        flags=read('success',res.success).reshape(-1) if res is not None else np.zeros(self.batch,bool)
        ok=np.isfinite(flags) & flags.astype(bool)
        require(len(ok)==self.batch,'Expected one selected result per request')
        row['success']=ok.tolist()
        for key in ('position_error','rotation_error'):
            v=getattr(res,key,None)
            if v is not None:
                row[key]=[float(x) if np.isfinite(x) else None for x in read(key,v).reshape(-1)]
        if self.plan:
            row.update(attempts=int(self.solver.last_planning_attempts),planned_duration_s=None,
                       path_calls={k:self.calls[k]-before[k] for k in self.calls},
                       source=getattr(res,'trajectory_source',None))
            if not ok[0]:
                row['failure_reason']='no_result' if res is None else 'solver_rejected'
            else:
                # Avoid trimming a missing backing trajectory in cuRobo's getter.
                js=None if getattr(res,'interpolated_trajectory',True) is None else res.get_interpolated_plan()
                decoded=self.active_path(js,row,read)
                if decoded is None:
                    # Preserve the raw success and mark its executable duration
                    # unavailable. No samples or endpoint errors were observed.
                    row['invalid_duration']=True
                    row['solutions'].append(dict(samples=0,violations=dict.fromkeys(CATEGORIES,0),
                                                 violation_samples={},pos_err_mm=None,rot_err_deg=None,
                                                 per_tool_mm=None,per_tool_deg=None))
                    print('H1_INVALID_PLAN',self.name,i,row['trajectory_error'],row.get('trajectory_shape'),flush=True)
                    return annotate(row)
                path,bad_samples=decoded
                for field in ('velocity','acceleration','jerk','dt'):
                    if getattr(js,field,None) is not None:
                        a=read(field,getattr(js,field))
                        if field in row['nonfinite_fields'] and a.size % len(path)==0:
                            bad_samples.update(np.flatnonzero(~np.isfinite(a.reshape(len(path),-1)).all(axis=1)))
                row['start_mismatch']=not bool(np.max(abs(path[0]-self.data['plan_start_q'][i]))<1e-4)
                duration=float(read('motion_time',res.motion_time()).item())
                row['invalid_duration']=not (np.isfinite(duration) and duration>0)
                row['planned_duration_s']=None if row['invalid_duration'] else duration
                checked=self.check.validate(path,q[0],extra_nonfinite=bad_samples)
                if row['locked_joint_samples']:
                    limits=checked['violation_samples']
                    limits['joint_limit']=sorted(set(limits.get('joint_limit',[]))|set(row['locked_joint_samples']))
                    checked['violations']['joint_limit']=len(limits['joint_limit'])
                row['solutions'].append(checked)
        elif ok.any() or getattr(res,'solution',None) is not None:
            out=read('solution',res.solution).reshape(self.batch,self.dim)
            for j in np.flatnonzero(ok):
                row['solutions'].append(dict(batch_index=int(j),**self.check.validate(out[j:j+1],q[j])))
        annotate(row)
        if not row['validation_passed']:
            print('H1_VIOLATION',self.name,i,row['violations'],'invalid_lanes',
                  [j for j,v in enumerate(row['verified_success']) if ok[j] and not v],
                  row['nonfinite_fields'],flush=True)
        return row


def receipt(name):
    return OUT/f'h1_{name}.json'


def fingerprint():
    return hashlib.sha256(b''.join((ROOT/'h1'/f).read_bytes() for f in
        ('baseline.py','baseline_utils.py','freeze.py','inputs.sha256','run_npu.sh'))).hexdigest()


def measured(suite):
    rows=[]
    info=dict(suite=suite.name,environment=suite.env,runner=fingerprint(),rows=rows,
              warmup_graph=suite.guard.total.copy())
    for i in range(suite.count):
        row=suite.run(i)
        rows.append(row)
        save(OUT/f'h1_{suite.name}.partial.json',info)
        print('H1_ROW',suite.name,i,round(row['plan_ms'],3),sum(row['success']),
              row.get('attempts'),row['graph'],flush=True)
    info['summary']=summary(rows)
    save(receipt(suite.name),info)
    print('H1_SUITE_OK',suite.name,json.dumps(info['summary']),flush=True)


# Pinned pre-change H1 runner. Its completed single-IK receipt predates
# per-row validation fields. Keep its original hash and file unchanged.
LEGACY_SINGLE='ee3b6860f7b12872095fa3b9116bcf67d7dbecf6e2748648ee0b0236e2802155'
# Last runner before the PRM-only warmup change. It records per-lane checks.
PRIOR_IK='94da83bfd9aa7ee65a7e3ebe478fe8f134acbaaeca4cd6369b1efd44c9fe8058'
# task-4625, before the 49-DoF RNEA change. Only its completed plan29 is reusable.
PRIOR_PLAN29='03bb39b3faffd23fdbaa2013741b13b4b7dfe53dc19f1646e74c4b88ee1afed9'


def replay_only(counts):
    return counts['replays']>0 and counts['captures']==counts['fallbacks']==0


def load(name):
    info=json.loads(receipt(name).read_bytes())
    current=info['runner']==fingerprint()
    # A prior single-device result is data only. Never use a receipt to select a device.
    env=info['environment']
    require(info['suite']==name.removeprefix('xray_') and str(env['device']).startswith(DEVICE_MODEL)
            and env['logical']==0 and env['physical']==(PHYSICAL if current else 1),
            'Receipt device or suite mismatch: '+name)
    if name not in ('ik_single','ik_batch','plan29'):
        require(current,'Stale worker receipt: '+name)
        return info
    legacy=name=='ik_single' and info['runner']==LEGACY_SINGLE
    expected=PRIOR_PLAN29 if name=='plan29' else PRIOR_IK
    require(current or legacy or info['runner']==expected,'Stale worker receipt: '+name)
    _,calls,batch=SUITES[name]
    require(env['dof']==29
            and env['dtype']=='FP32' and not env['hf32'] and env['graph']=='NPUGraph'
            and env['max_fk_abs_error']<1e-4 and env['manifest_sha256']==sha(ROOT/'manifest.json')
            and env['tasks_sha256']==sha(ROOT/'tasks/g1_29dof_tasks_32.json'),'Prior contract mismatch: '+name)
    rows=info['rows']
    require([r['idx'] for r in rows]==list(range(calls)) and
            all(len(r['success'])==batch and replay_only(r['graph']) for r in rows),'Incomplete receipt: '+name)
    if name=='plan29':
        checks=env['seed_graphs']
        require(env.get('rnea',STOCK)==STOCK and replay_only(env['plan_replay_check'])
                and set(checks)=={'linear','prm'} and all(len(items)==2 and
                all(v['max_abs_error']<1e-4 and replay_only(v['graph']) for v in items)
                for items in checks.values()),'Prior planning graph or parity mismatch')
        require(all(1<=r['attempts']<=5 and 'trajopt' in r['path_calls'] for r in rows),
                'Incomplete plan29 telemetry')
        env['rnea']=STOCK
    if not legacy:
        require(info['summary']==summary(rows) and all(annotate(dict(r))==r for r in rows),
                'Receipt mismatch: '+name)
    else:
        for row in rows:
            annotate(row)
        updated=summary(rows)
        require(updated['validation_passed'] and all(updated[k]==v for k,v in info['summary'].items()),
                'Prior IK summary mismatch')
        info['summary']=updated
    if not current:
        info.update(reused=True,receipt_sha256=sha(receipt(name)))
    return info


def profile(suite):
    baseline=load(suite.name)
    require(suite.env['physical']==PHYSICAL and suite.env['device']==baseline['environment']['device'],
            'X-Ray device mismatch')
    require(suite.env['tasks_sha256']==baseline['environment']['tasks_sha256'],'Task hash drift')
    require(suite.env['rnea']==baseline['environment']['rnea'],'X-Ray RNEA backend mismatch')
    rows=baseline['rows']
    eligible=[r for r in rows if r['path_calls']['trajopt']]
    require(eligible,'No stock TrajOpt calls, check IK results')
    good=[r for r in eligible if r['success'][0]] or eligible
    median=float(np.median([r['plan_ms'] for r in good]))
    ordered=sorted(good,key=lambda r:abs(r['plan_ms']-median))
    out=dict(suite=suite.name,environment=suite.env,runner=fingerprint(),
             baseline_physical=baseline['environment']['physical'],
             baseline_receipt_sha256=sha(receipt(suite.name)),
             attempt_histogram=baseline['summary']['attempt_histogram'],profiles={},unprofiled_violations=[])
    for direct in (False,True):
        key='Direct' if direct else 'L-BFGS'
        path='direct' if direct else 'trajopt'
        if direct:
            # Auxiliary diagnostic only. Stock plan_pose otherwise always runs TrajOpt.
            suite.solver.config.always_run_trajopt=False
            suite.solver.config.enable_trajopt=False
            indices=[r['idx'] for r in ordered]+[r['idx'] for r in rows if r not in ordered]
            for i in indices:
                prev=suite.calls['direct']
                fn,_=suite.prepare(i,True)
                res=fn()
                suite.sync()
                if suite.calls['direct']>prev:
                    break
            else:
                raise RuntimeError('No Direct evaluation reached on the frozen suite')
        else:
            indices=[r['idx'] for r in ordered]
        first=None
        for i in indices:
            candidate=suite.run(i,direct)
            if not candidate['validation_passed']:
                out['unprofiled_violations'].append(dict(route=key,row=candidate))
            if not candidate['path_calls'][path]:
                continue
            if first is None:
                first=candidate
            if candidate['success'][0]:
                first=candidate
                break
        require(first is not None,f'No {key} call observed')
        trace=OUT/'h1_traces'/f'{suite.name}_{path}_{time.time_ns()}'
        trace.mkdir(parents=True)
        row=suite.run(first['idx'],direct,trace)
        require(first['success']==row['success'] and first['attempts']==row['attempts'],
                'Profile replay differs in success or attempt count')
        require(row['path_calls'][path]>0 and row['path_calls']['trajopt' if direct else 'direct']==0,
                f'Profile route changed: {row["path_calls"]}')
        row['unprofiled_wall_ms']=first['plan_ms']
        row['mode']='auxiliary direct-only seed evaluation, max_attempts=1' if direct else 'stock TrajOpt'
        row['outcome']=('verified' if row['verified_success'][0] else
                        'invalid' if row['success'][0] else 'rejected')
        out['profiles'][key]=row
        save(OUT/f'h1_xray_{suite.name}.partial.json',out)
        print('H1_XRAY',suite.name,key,row['idx'],row['outcome'],row['profile']['device_ms'],
              row['profile']['host_gap_ms'],flush=True)
    out.update(totals(list(out['profiles'].values())+[v['row'] for v in out['unprofiled_violations']]))
    save(receipt('xray_'+suite.name),out)


def merge(xray):
    if xray:
        report=dict(suites={n:load('xray_'+n) for n in ('plan29','plan49')},
                    device_ms='Union of device kernel intervals from one profiled call',
                    host_gap_ms='Profiled synchronized wall minus device union, includes profiler overhead and idle time',
                    attempts='Stock baseline histogram; Direct is a separate diagnostic')
        report.update(totals(list(report['suites'].values())))
        report['violation_scope']='Profiled calls and unprofiled diagnostic candidates only, excluding baseline'
        name='g1_baseline_xray'
    else:
        suites={n:load(n) for n in SUITES}
        for n,(_,calls,batch) in SUITES.items():
            info=suites[n]
            require(len(info['rows'])==calls and info['summary']['total']==calls*batch,n)
            require(info['summary']==summary(info['rows']),n)
            require(all(r['graph']['replays']>0 and r['graph']['captures']==r['graph']['fallbacks']==0
                        for r in info['rows']),n)
            require(all(annotate(dict(r))==r for r in info['rows']),n+' invalid row accounting')
        report=dict(suites=suites,runner=fingerprint(),
                    timing='Synchronized solve_pose or plan_pose wall ms per call, excluding FK, verification and profiler',
                    quality='Max across four tools per success, FP64 URDF FK on returned FP32 states',
                    checks='Finite values, joint limits (including returned locked coordinates within 1e-4), self and scene collision on selected IK states and interpolated trajectories. Missing or unusable successful plans have zero checked samples and fail validation.',
                    graph='NPUGraph.capture_begin, NPUGraph.replay and GraphExecutor._execute_direct counters',
                    planning=dict(max_attempts=5,enable_graph_attempt=2,num_ik_seeds=16,num_trajopt_seeds=4,
                                  always_run_trajopt=True,enable_timeopt=True))
        report.update(totals([s['summary'] for s in suites.values()]))
        report['success_definition']='success counts solver selections. verified_success also requires independent checks.'
        report['violation_units']='Samples per category. Nonfinite metadata without a bad sample counts once per affected request. Indices are zero-based.'
        report['reused_suites']=[k for k,v in suites.items() if v.get('reused')]
        name='g1_baseline_report'
    report['physical_by_suite']={k:v['environment']['physical'] for k,v in report['suites'].items()}
    print('H1_DEVICES',name,report['physical_by_suite'],flush=True)
    print('H1_VALIDATION',name,report['validation_passed'],report['violations'],flush=True)
    save(OUT/(name+'.json'),report)
    print('H1_SAVED',name,sha(OUT/(name+'.json')),flush=True)


def rnea_compile_error(exc):
    # Only permit a clean-process retry for the chunked Triton compiler failure.
    in_rnea=False
    compiler=False
    seen=set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        message=str(exc)
        if 'H1_GRAPH_STOP' in message:
            return False
        compiler |= (type(exc).__name__=='MLIRCompilationError'
                     or 'Failed to run BiShengHIR pipeline' in message)
        in_rnea |= any((Path(f.filename).name=='triton_v2_rnea.py' and f.name=='_run_chunked_fwd')
                       or Path(f.filename).name.startswith('v5_rnea_chunked_')
                       for f in traceback.extract_tb(exc.__traceback__))
        exc=exc.__cause__ or exc.__context__
    return compiler and in_rnea


def run_plan49(preferred=TORCH_RNEA):
    # Both six- and two-link kernels failed BiShengHIR on this target.
    require(preferred in (CHUNK2,TORCH_RNEA),'Unexpected plan49 backend')
    # Do not reuse a process after a compiler failure inside graph setup.
    cmd=[sys.executable,'-B','-u',__file__,'plan49']
    rc=subprocess.run(cmd+[preferred]).returncode
    if preferred==CHUNK2 and rc==RNEA_COMPILE_FAILED:
        print('H1_RNEA_RETRY plan49 torch_fp32 NPUGraph',flush=True)
        rc=subprocess.run(cmd+[TORCH_RNEA]).returncode
    return rc


def main(arg,backend=None):
    if arg in ('report','xray'):
        merge(arg=='xray')
    elif arg in ('ik_single','ik_batch','plan29') and receipt(arg).is_file():
        prior=load(arg)
        print('H1_SUITE_REUSED',arg,'physical='+str(prior['environment']['physical']),
              json.dumps(prior['summary']),flush=True)
    elif arg=='plan49' and backend is None:
        return run_plan49()
    else:
        task=arg.removeprefix('xray_')
        if arg=='xray_plan49':
            backend=load(task)['environment']['rnea']
        with contextlib.ExitStack() as stack:
            try:
                suite=Suite(stack,task,backend or STOCK)
            except Exception as exc:
                if arg!='plan49' or backend!=CHUNK2 or not rnea_compile_error(exc):
                    raise
                print('H1_RNEA_COMPILE_FAILED',type(exc).__name__,str(exc)[-300:],flush=True)
                return RNEA_COMPILE_FAILED
            if arg==task:
                measured(suite)
            else:
                profile(suite)


if __name__=='__main__':
    sys.exit(main(*sys.argv[1:]))
