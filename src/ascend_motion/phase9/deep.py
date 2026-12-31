import ctypes as c
from pathlib import Path
import numpy as np
import torch
_lib=c.CDLL(str(Path(__file__).resolve().parents[1]/'deep.so'))
_fn=_lib.refine
P=c.c_void_p
_fn.argtypes=[P,c.c_int,P,P,P,c.c_float,P,P,P]
_fn.restype=c.c_int
def refine(cert,q,w0,w1,t0):
    n=q.shape[0]
    if (cert.dof!=7 or cert.B!=256 or not 2<=n<=128 or cert.max_depth<3
        or cert._cpp_batch_graph is None or cert._domain_error is not None
        or cert.max_total_samples<4*n-3):return None
    key=(id(cert.L_world_np),id(cert.L_self_np))
    if getattr(cert,'_deep_key',None)!=key:
        coeff=np.ascontiguousarray(np.stack((cert.L_world_np,cert.L_self_np)),dtype=np.float32)
        if coeff.size!=14 or not np.all(np.isfinite(coeff)) or np.any(coeff<0):return None
        cert._deep_key=key
        cert._deep=(coeff,torch.empty((256,7),device='cpu',dtype=torch.float32),(c.c_float*2)())
    coeff,mid,mins=cert._deep
    a=(q.data_ptr(),n,w0.data_ptr(),w1.data_ptr(),coeff.ctypes.data,cert.cert_eps,mid.data_ptr())
    nb=_fn(*a,None,mins)
    if nb<0 or 4*n-3+nb>cert.max_total_samples:return None
    if nb:
        cm=cert._cpp_mod.cpp_eval_batch(cert._cpp_batch_graph,cert._q_in,cert._out_ws,mid,nb,7)
        if _fn(*a,cm.data_ptr(),mins)!=nb:return None
    waves=2+int(nb>0)
    samples=4*n-3+nb
    from time import perf_counter
    ms=(perf_counter()-t0)*1000
    for name,v in [('calls',1),('certified',1),('total_waves',waves),('total_samples',samples),('total_ms',ms)]:
        cert.stats[name]+=v
    return True,dict(levels=waves,waves=waves,samples=samples,min_w_mm=mins[0]*1000,min_s_mm=mins[1]*1000,ms=ms)
