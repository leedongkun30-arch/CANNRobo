"""H2 and H1's pinned H4, with the original self-collision code on 49-DoF."""
import sys
import hashlib
from collections import Counter
from unittest.mock import patch

import planner
from planner import h, HERE, base

H4_SHA='fa90042c982a2b5c1868bc5fcd0cb221a594d3134e8b3715ee33dfd07154bf44'
src=planner.sources+['integrated.py','h4_collision.py','profile_h2.py']
key=hashlib.sha256((base.original_fingerprint+''.join(h.sha(HERE/f) for f in src)).encode()).hexdigest()
h.fingerprint=lambda:key
h.OUT=HERE/('combined_'+key[:10])
h.OUT.mkdir(exist_ok=True)
print('COMBINED',h.OUT,flush=True)


def install_h4(stack):
    original=h.setup
    def setup(*args):
        cfg,sync,guard,env=original(*args)
        import triton_v2_cuboid as mod
        import h4_collision as trial
        h.require(h.sha(HERE/'h4_collision.py')==H4_SHA,'Unexpected H4 kernel')
        stock=mod._run_self_coll_topk_sbh
        info=env['h4']=dict(sha256=H4_SHA,shapes=Counter(),timed_replays=0)
        cls=h.torch.npu.NPUGraph
        begin,end,replay=cls.capture_begin,cls.capture_end,cls.replay
        active,marked=[],set()
        def start(obj,*a,**kw):
            result=begin(obj,*a,**kw)
            marked.discard(id(obj))
            active.append(id(obj))
            return result
        def finish(obj,*a,**kw):
            result=end(obj,*a,**kw)
            h.require(active.pop()==id(obj),'Unbalanced capture')
            return result
        def play(obj,*a,**kw):
            if guard.active and id(obj) in marked:
                info['timed_replays']+=1
            return replay(obj,*a,**kw)
        def dispatch(*a):
            n,s,grad=a[10:]
            if not trial.eligible(a[5],n,s):
                return stock(*a)
            h.require(not guard.active,'H4 uncaptured dispatch')
            if active:
                marked.add(active[-1])
            info['shapes'][f'{n}x{s} grad={grad}']+=1
            return trial.run(mod,*a)
        for obj,name,fn in [(cls,'capture_begin',start),(cls,'capture_end',finish),
                            (cls,'replay',play),(mod,'_run_self_coll_topk_sbh',dispatch)]:
            stack.enter_context(patch.object(obj,name,fn))
        return cfg,sync,guard,env
    stack.enter_context(patch.object(h,'setup',setup))


def suite(stack,name,rnea):
    if h.SUITES[name][0]==29:
        install_h4(stack)
    if name.startswith('ik_'):
        return base.Suite(stack,name,rnea)
    from profile_h2 import ProfileSuite
    return ProfileSuite(stack,name,rnea)


measure=h.measured
def measured(instance):
    if 'h4' in instance.env:
        instance.env['h4']['timed_replays']=0
    for counters in instance.guard.measured.values():
        counters.update(captures=0,replays=0)
    measure(instance)
    if instance.plan:
        h.profile(instance)
h.measured=measured
h.Suite=suite
if __name__=='__main__':
    arg=sys.argv[1]
    sys.exit(h.main(arg,h.TORCH_RNEA if arg=='plan49' else None))
