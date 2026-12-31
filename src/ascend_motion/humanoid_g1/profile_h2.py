"""Paired auxiliary routes. Use H1's profile samples independently of H2 outcomes."""
from pathlib import Path
import json
import time
import sys
import planner
from planner import h,HERE


class ProfileSuite(planner.PlannerSuite):
    def __init__(self,stack,name,backend):
        super().__init__(stack,name,backend)
        self.stack=stack

    def start_direct(self):
        from cube import install_cubeplan
        from wave import NPUBatchedLipschitzCertifier
        from direct import install_p6b_direct
        s=self.solver
        cp=self.stack.enter_context(install_cubeplan(s,enable_chomp_lbfgs=False,
            fast_certify_capacity=s.trajopt_solver.config.interpolation_buffer_size,
            proxy_sphere_threshold=self.data['total_spheres'],wide_seed_ik_sphere_threshold=-1,
            enable_octree_tier2=False,prm_activation_m=0.,fastcert_clearance_m=0.))
        cert=NPUBatchedLipschitzCertifier(s)
        cert.prewarm()
        start=self.data['plan_start_q'][0]
        state=h.JointState.from_position(self.cfg.to_device([self.data['plan_goal_q'][0]]),
                                         joint_names=s.kinematics.joint_names)
        goal=s.kinematics.compute_kinematics(state).tool_poses.as_goal()
        warm=h.JointState.from_position(self.cfg.to_device([start]),joint_names=s.kinematics.joint_names)
        s.reset_seed()
        cp['state']['bypass_enabled']=False
        s.plan_pose(goal,warm,max_attempts=2,enable_graph_attempt=1)
        self.fast=install_p6b_direct(s,cp,cert)
        self.fast.prewarm(start,goal)
        h.require(self.fast.captured,'Missing direct graph')
        s.h2_stats['direct']=self.fast.stats
        s.h2_stats['wave']=cert.stats
        original=self.fast.try_dispatch
        def record(*a,**kw):
            n=self.fast.stats['calls']
            result=original(*a,**kw)
            if self.fast.stats['calls']>n:
                self.calls['direct']+=1
            return result
        self.fast.try_dispatch=record


    def prepare(self,i,direct=False):
        if hasattr(self,'fast'):
            self.fast.cp_ctx['state']['bypass_enabled']=direct
            self.fast.captured=direct
        return super().prepare(i,direct)


def paired(suite):
    info=h.load(suite.name)
    r=h.receipt(suite.name)
    reference=json.loads((HERE/'g1_baseline_xray.json').read_bytes())['suites'][suite.name]
    for prior in (info,reference):
        h.require(suite.env['tasks_sha256']==prior['environment']['tasks_sha256'],'Profile task mismatch')
    out=dict(suite=suite.name,environment=suite.env,runner=h.fingerprint(),
             baseline_receipt_sha256=h.sha(r),attempt_histogram=info['summary']['attempt_histogram'],
             profiles={},unprofiled_violations=[])
    for tag,prev in reference['profiles'].items():
        direct=tag=='Direct'
        key='direct' if direct else 'trajopt'
        if direct and not hasattr(suite,'fast'):
            suite.start_direct()
        cfg=suite.solver.config
        cfg.enable_trajopt=cfg.always_run_trajopt=not direct
        i=prev['idx']
        fn,_=suite.prepare(i,direct)
        fn()
        suite.sync()
        first=suite.run(i,direct)
        trace=h.OUT/'traces'/f'{suite.name}_{key}_{time.time_ns()}'
        trace.mkdir(parents=True)
        row=suite.run(i,direct,trace)
        h.require(first['success']==row['success'] and first['attempts']==row['attempts'],'Profile drift')
        for item in (first,row):
            h.require(item['path_calls'][key] and not item['path_calls']['trajopt' if direct else 'direct'],
                      f"Mixed route {item['path_calls']}")
            h.require(item['validation_passed'],'Profile validation failure')
        row.update(mode='auxiliary direct only' if direct else 'TrajOpt only',
                   unprofiled_wall_ms=first['plan_ms'],outcome='verified' if row['verified_success'][0] else 'rejected',
                   baseline={k:prev['profile'][k] for k in ('profiled_wall_ms','device_ms','host_gap_ms')})
        out['profiles'][tag]=row
        print('H2_XRAY',suite.name,tag,row['outcome'],row['profile']['device_ms'],flush=True)
        h.save(h.OUT/f'h1_xray_{suite.name}.partial.json',out)
    out.update(h.totals(list(out['profiles'].values())))
    h.save(h.receipt('xray_'+suite.name),out)


h.profile=paired
h.Suite=ProfileSuite
if __name__=='__main__':
    sys.exit(h.main(sys.argv[1]))
