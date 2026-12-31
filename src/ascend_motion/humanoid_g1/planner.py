"""H2 adaptive planning stack. Keep warmup and timed captures strictly separate."""
from unittest.mock import patch
import hashlib
import sys

import numpy as np
import solver as base
from solver import h, HERE
from routes import Feasibility

import guard
guard.install(h)
h.OUT=HERE/'standalone_final'
h.OUT.mkdir(exist_ok=True)
sources=['envelope.py','guard.py','rnea.py','cube.py','planner.py','solver.py','direct.py','wave.py','adaptive.py','routes.py',
         'fk_adapter.py','p6a_cpp_patch.py','p6a_cpp_trajopt.cpp','p7a_cpp_prm.cpp',
         'p6b_cpp_direct.cpp','geometry.cpp']
key=hashlib.sha256(b''.join((HERE/n).read_bytes() for n in sources)).hexdigest()
h.fingerprint=lambda:key


def wide_solver(stack,cfg,data,rnea):
    from curobo.motion_planner import MotionPlannerCfg
    create=MotionPlannerCfg.create
    def create_wide(*a,**kw):
        kw.update(num_ik_seeds=64,num_trajopt_seeds=16)
        return create(*a,**kw)
    from curobo._src.types.pose import Pose
    from scipy.spatial.transform import Rotation
    def affine(pose):
        q=h.host(pose.quaternion)
        rot=Rotation.from_quat(np.roll(q,-1,axis=-1).reshape(-1,4)).as_matrix()
        return np.concatenate((rot,h.host(pose.position).reshape(-1,3,1)),axis=-1).astype(np.float32)
    with patch.object(MotionPlannerCfg,'create',staticmethod(create_wide)),patch.object(Pose,'get_numpy_affine_matrix',affine):
        return base.make_stock(stack,cfg,data,True,1,rnea)


def install(suite,stack,backend):
    from routes import attach_retry
    s=suite.solver
    data=suite.data
    cfg=suite.cfg
    stats=s.h2_stats
    to_state=lambda q:h.JointState.from_position(cfg.to_device([q]),joint_names=s.kinematics.joint_names)
    # Separate graph storage for B=16. Do not recapture the B=4 planner.
    wide=wide_solver(stack,cfg,data,backend)
    from envelope import install as install_margin
    if suite.check.fixed:
        install_margin(wide,h,stack,stats.setdefault('wide_margin',{}),cap=0.005)
    stats['wide_seed_parity']=h.warm_seed_graphs(wide,cfg,data,suite.guard,suite.sync)
    warm=dict(data)
    for key in ('plan_start_q','plan_goal_q'):
        warm[key]=data[key]*2
    h.warm_planner(wide,cfg,warm)
    from envelope import wrap_periodic
    wrap_periodic(wide,suite.check,stack)
    wide.config.always_run_trajopt=False
    stats['wide_rrt']=attach_retry(stack,wide,use_cube=True)
    def warm_goal(q):
        return s.kinematics.compute_kinematics(to_state(q)).tool_poses.as_goal()
    for i in range(2):
        wide.reset_seed()
        wide.plan_pose(warm_goal(data['plan_goal_q'][i]),to_state(data['plan_start_q'][i]),
                       max_attempts=1,enable_graph_attempt=i)
        suite.sync()
    print("WIDE_READY")
    start=data['plan_start_q'][0]
    goal=warm_goal(data['plan_goal_q'][0])
    stats['retry']=attach_retry(stack,s,use_cube=bool(suite.check.fixed))
    stats['wide_calls']=stats['wide_successes']=0
    for method,key in [('solve_pose','trajopt'),('evaluate_pose_seed','direct')]:
        def tracked(*args,fn=getattr(wide.trajopt_solver,method),label=key,**kwargs):
            suite.calls[label]+=1
            return fn(*args,**kwargs)
        stack.enter_context(patch.object(wide.trajopt_solver,method,tracked))
    print("RETRY_READY")
    check=Feasibility(suite.check,data['tool_frames'],.01)

    original=s.plan_pose
    def checked(goal,state,*args,**kw):
        q=h.host(state.position).reshape(1,-1)
        pos=h.host(goal.reorder_links(check.tools).position)
        reason=check.reject(q,pos)
        if reason:
            stats[reason]=stats.get(reason,0)+1
            s._last_planning_attempts=0
            return None
        attempts=int(kw.get("max_attempts",5))
        if attempts<2:
            return original(goal,state,*args,**kw)
        kw["max_attempts"]=attempts-1
        result=original(goal,state,*args,**kw)
        if result is not None and result.success.any().item():
            return result
        stats['wide_calls']+=1
        wide.reset_seed()
        retry=wide.plan_pose(goal,state,max_attempts=1,enable_graph_attempt=1)
        s._last_planning_attempts+=int(wide.last_planning_attempts)
        if retry is not None and retry.success.any().item():
            stats['wide_successes']+=1
        return retry
    stack.enter_context(patch.object(s,'plan_pose',checked))
    for _ in range(2):
        s.reset_seed()
        s.plan_pose(goal,to_state(start),max_attempts=5,enable_graph_attempt=2)
        suite.sync()


class PlannerSuite(base.Suite):
    def __init__(self,stack,name,backend):
        super().__init__(stack,name,backend)
        if self.dim==49:
            h.require(self.env["rnea_parity"]["strict_abs_passed"],"strict torque gate")
        print('PRIMARY_MEASURE',self.solver.h2_stats)
        install(self,stack,backend)
        self.env["native_graph"]=self.guard.measured
        self.env['timed_cpp_fallbacks']=0

    def run(self,*args,**kw):
        def counts():
            stats=self.solver.h2_stats
            return stats['trajopt_cpp_fallbacks']+sum(stats[k]['rrt_cpp_fallbacks'] for k in ('retry','wide_rrt'))
        before=counts()
        row=super().run(*args,**kw)
        delta=counts()-before
        self.env['timed_cpp_fallbacks']+=delta
        h.require(delta==0,'Unexpected native loop fallback')
        return row


h.Suite=PlannerSuite
if __name__=='__main__':
    arg=sys.argv[1]
    sys.exit(h.main(arg,h.TORCH_RNEA if arg=='plan49' else None))
