"""Optimizer-only self-collision margin, and equivalent periodic pose seeds."""
from copy import copy
from unittest.mock import patch
import numpy as np
import torch


def install(s, h, stack, stats, cap=0.002):
    ts=s.trajopt_solver
    start=s.ik_solver.default_joint_position.reshape(1,-1)
    state=h.JointState.from_position(start,joint_names=s.kinematics.joint_names)
    spheres=s.kinematics.compute_kinematics(state).robot_spheres
    if hasattr(spheres,'_soa_pack') and spheres._soa_pack is not None:
        xyz,radii=spheres._soa_pack[:2]
        points=h.host(xyz).reshape(3,-1).T
        radius=h.host(radii).reshape(-1)
    else:
        sph=h.host(spheres).reshape(-1,4)
        points,radius=sph[:,:3],sph[:,3]
    for ro in ts.optimizer_rollouts:
        for cost in ro.get_cost_component_by_name('self_collision'):
            if cost is None:
                continue
            cfg=copy(cost.config)
            kin=copy(cfg.self_collision_kin_config)
            idx=h.host(kin.collision_pairs).reshape(-1,2)
            a,b=idx.T
            gap=np.linalg.norm(points[a]-points[b],axis=-1)-radius[a]-radius[b]
            # Keep permanently adjacent pairs from dominating the max reduction.
            margin=np.full(len(points),cap)
            for side in (a,b):
                np.minimum.at(margin,side,np.maximum(gap,0)*.35)
            pad=kin.sphere_padding
            kin.sphere_padding=pad+torch.as_tensor(margin,device=pad.device,dtype=pad.dtype).reshape_as(pad)
            cfg.self_collision_kin_config=kin
            stack.enter_context(patch.object(cost,'config',cfg))
            stats['optimizer_margin_m']=[float(margin.min()),float(margin.mean()),float(margin.max())]
    print('ENVELOPE',stats.get('optimizer_margin_m'),flush=True)


def wrap_periodic(planner,checker,stack):
    if checker.fixed:
        return
    names=[checker.names.index(n) for n in checker.base[3:]]
    if names!=list(range(names[0],names[0]+3)):
        raise ValueError('Noncontiguous root rotations')
    r=slice(names[0],names[-1]+1)
    device=planner.trajopt_solver.device_cfg.device
    lo=torch.as_tensor(checker.lo[r],device=device,dtype=torch.float32)
    hi=torch.as_tensor(checker.hi[r],device=device,dtype=torch.float32)
    shift=torch.tensor([np.pi,np.pi,np.pi],device=device,dtype=torch.float32)
    sign=torch.tensor([1.,-1.,1.],device=device,dtype=torch.float32)
    original=planner.ik_solver.solve_pose
    def solve(*args,**kw):
        result=original(*args,**kw)
        state=kw.get('current_state')
        if state is None:
            return result
        # Intrinsic XYZ has two equivalent Euler branches, each periodic by 2*pi.
        origin=state.position[...,r].view(-1,1,3)
        angles=result.solution[...,r]
        def nearest(v):
            candidate=v+torch.round((origin-v)/(2*np.pi))*(2*np.pi)
            return torch.where(((candidate>=lo)&(candidate<=hi)).all(-1,keepdim=True),candidate,angles)
        a=nearest(angles)
        b=nearest(angles*sign+shift)
        use_b=(b-origin).abs().amax(-1,keepdim=True)<(a-origin).abs().amax(-1,keepdim=True)
        owned=copy(result)
        owned.solution=result.solution.clone()
        owned.solution[...,r].copy_(torch.where(use_b,b,a))
        return owned
    stack.enter_context(patch.object(planner.ik_solver,'solve_pose',solve))
