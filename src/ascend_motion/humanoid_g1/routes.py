"""Static-table H2 planner hooks, independent of query IDs and task generation."""
from unittest.mock import patch
import numpy as np


class Feasibility:
    """Exact G1 start geometry and conservative necessary multi-tool reach tests."""
    def __init__(self, checker, tools, tolerance):
        self.check = checker
        self.tools = list(tools)
        self.tol = tolerance
        parents = {c:(p,float(np.linalg.norm(t))) for p,c,t,*_ in checker.chain}
        paths = []
        for tool in tools:
            p = {tool:0.}
            while tool in parents:
                parent,d = parents[tool]
                p[parent] = p[tool]+d
                tool = parent
            paths.append(p)
        self.pair_bound=np.array([[min(a[k]+b[k] for k in a.keys()&b.keys())
                                  for b in paths] for a in paths])
        self.reach=np.array([x['base_link'] for x in paths])
        if checker.fixed:
            self.low=self.high=np.array([checker.fixed[x] for x in checker.base[:3]])
        else:
            ix=[checker.names.index(x) for x in checker.base[:3]]
            self.low,self.high=checker.lo[ix],checker.hi[ix]

    def reject(self,q,xyz):
        if not np.isfinite(q).all() or not np.isfinite(xyz).all():
            return 'nonfinite'
        if any(self.check.validate(q,q[0])['violations'].values()):
            return 'invalid_start'
        pos=xyz.reshape(-1,3).astype(np.float64)
        if len(pos)!=len(self.tools):
            raise ValueError("Expected one goal for every frame")
        d=np.linalg.norm(pos-np.clip(pos,self.low,self.high),axis=1)
        pair=np.linalg.norm(pos[:,None]-pos[None,:],axis=-1)
        if (d>self.reach+self.tol).any() or (pair>self.pair_bound+2*self.tol).any():
            return 'unreachable'
        return None


def attach_retry(stack, planner, wide=None, use_cube=True):
    from adaptive import install_p7a_retry
    context={}
    if use_cube:
        from cube import CubePlanFrontierPRM
        prm=CubePlanFrontierPRM(planner,num_goals=planner.trajopt_solver.config.num_seeds,
                                activation_distance=0.)
        prm.prewarm()
        context['cube_prm']=prm
        context['state']={'prm_clean_seed':False}
        gp=planner.graph_planner
        original=gp.find_path
        def search(x_start,x_goal,*args,**kw):
            state=context['state']
            state['prm_clean_seed']=False
            # Frontier PRM operates on a shared start. Warmup can use distinct starts.
            if not planner._warming_up:
                res=prm.find_path(x_start,x_goal,query_mask=kw.get('query_mask'),
                                  interpolation_steps=kw.get('interpolation_steps',72))
                if res is not None:
                    state['prm_clean_seed']=True
                    return res
            return original(x_start,x_goal,*args,**kw)
        stack.enter_context(patch.object(gp,'find_path',search))
    return stack.enter_context(install_p7a_retry(planner,context,wide_planner=wide,
        wide_start_attempt=4,wide_max_attempts=1,enable_start_cert=False,
        ik_fail_early_exit=0,dedup_failed_seeds=False,enable_rrt_cpp_loop=True))


def build_checker(check):
    import geometry_h2
    names={'base_link':0}
    frames=[]
    for parent,child,t,r,j,a in check.chain:
        frames.append([names[parent],-1 if j is None else j,-1 if a is None else a,
                       *t,*r.ravel()])
        names[child]=len(names)
    spheres=[[names[n],*p] for n in check.links for p in check.local[n]]
    arrays=[np.asarray(frames,dtype=np.float64),np.column_stack((spheres,check.radii)),
            np.column_stack((check.a,check.b)).astype(np.int32),np.array([check.lo,check.hi]),
            np.array([[check.names.index(n),0] if n in check.names else [-1,check.fixed[n]]
                      for n in check.base],dtype=np.float64),
            np.array([check.table['pose'][:3],check.table['dims']])]
    return lambda q, success: geometry_h2.select_rank(q,success,*arrays)
