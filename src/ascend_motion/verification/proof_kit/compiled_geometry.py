"""Owning Python binding to the float64 FK and adaptive polyline collision engine."""
import ctypes as ct
from pathlib import Path
import weakref

import numpy as np

from franka_audit import clearance_motion_bounds

import sys

LIBRARY = Path(__file__).resolve().with_name(
    "franka_geometry.dll" if sys.platform == "win32" else "libfranka_geometry.so"
)
_lib=ct.CDLL(str(LIBRARY))
_I=ct.c_int32
_D=ct.c_double
_P=ct.c_void_p
_F64=np.ctypeslib.ndpointer(np.float64,flags=("C_CONTIGUOUS","ALIGNED"))
_I32=np.ctypeslib.ndpointer(np.int32,flags=("C_CONTIGUOUS","ALIGNED"))
_lib.fc_create.argtypes=[_I,_I,_I32,_F64,_D,_I,_I32,_F64,_I,_I32,_F64,_I,_F64,_F64]
_lib.fc_create.restype=_P
_lib.fc_clear.argtypes=[_P,_I,_F64,_F64]
_lib.fc_clear.restype=ct.c_int
_lib.fc_direct.argtypes=[_P,_I,_F64,_I,_I32,_I,_I32,_F64]
_lib.fc_direct.restype=ct.c_int
_lib.fc_free.argtypes=[_P]
_lib.fc_free.restype=None
_lib.fc_last_error.argtypes=[]
_lib.fc_last_error.restype=ct.c_char_p
_EMPTY=np.empty(0,np.int32)


def _f64(x):
    return np.ascontiguousarray(x,dtype=np.float64)


def _i32(x):
    return np.ascontiguousarray(x,dtype=np.int32)


def _error():
    message=_lib.fc_last_error()
    return ValueError(message.decode() if message else "compiled geometry error")


class CompiledGeometry:
    """Immutable scene and locked-finger model; every calculation uses caller-owned result buffers."""

    def __init__(self,model,scene):
        ids={model.base:0}
        ji,jd=[],[]
        for parent,child,t,r,axis,joint,kind in model.joints:
            if parent not in ids or child in ids:
                raise ValueError("Expected parent-before-child tagged kinematics")
            ids[child]=len(ids)
            ji.append((ids[parent],ids[child],joint if joint is not None else -2 if kind=="prismatic" else -1))
            jd.append(np.r_[t,r.reshape(9),axis])
        links=[ids[name] for name in model.sphere_links for _ in model.local_centers[name]]
        centers=np.concatenate([model.local_centers[name] for name in model.sphere_links])
        sphere=np.column_stack((centers,model.radii))
        pairs=np.column_stack((model.pair_a,model.pair_b))
        p,r,h=scene
        boxes=np.concatenate((_f64(p).reshape(-1,3),_f64(r).reshape(-1,9),_f64(h).reshape(-1,3)),axis=1)
        motion=np.column_stack(clearance_motion_bounds(model))
        self._handle=_lib.fc_create(len(ids),len(ji),_i32(ji),_f64(jd),model.finger_position,len(sphere),_i32(links),_f64(sphere),
                                    len(pairs),_i32(pairs),_f64(model.pair_radii),len(boxes),_f64(boxes),_f64(motion))
        if not self._handle:raise _error()
        self._finalizer=weakref.finalize(self,_lib.fc_free,self._handle)

    def close(self):
        self._finalizer()
        self._handle=None

    def __enter__(self):
        if not self._handle:raise ValueError("Geometry has been closed")
        return self

    def __exit__(self,*_):
        self.close()

    def clearances(self,q):
        """Return per-sample [minimum sphere/OBB, minimum non-ignored self pair] in meters."""
        q=_f64(q)
        if q.ndim==1 and q.size==7:q=q.reshape(1,7)
        if q.ndim!=2 or q.shape[1]!=7 or len(q)>2**31-1:raise ValueError("Expected N x 7 joints")
        out=np.empty((len(q),2),np.float64)
        if _lib.fc_clear(self._handle,len(q),q,out):raise _error()
        return out

    def direct(self,command,segments=None,mode="nearer"):
        """Return collision proof fields; caller binds start, joint limits and terminal goal separately.

        Empty explicit subset certifies vacuously. No subset requests all path edges,
        including a single-command pose. Lower on failure covers only accepted leaves.
        """
        q=_f64(command)
        if q.ndim!=2 or q.shape[1]!=7 or not len(q) or len(q)>2**31-1:raise ValueError("Expected a nonempty N x 7 path")
        if mode not in ("nearer","cone"):raise ValueError("Expected nearer or cone")
        if segments is None:
            indices=_EMPTY
            count=-1
        else:
            raw=np.asarray(segments)
            if raw.ndim!=1 or (raw.size and (raw.dtype.kind not in "iu" or raw.min()<0 or raw.max()>=len(q)-1)):
                raise ValueError("Expected one-dimensional integer chord indices")
            indices=np.unique(_i32(raw))
            count=len(indices)
        counts=np.empty(4,np.int32)
        out=np.empty(4,np.float64)
        if _lib.fc_direct(self._handle,len(q),q,count,indices,int(mode=="cone"),counts,out):raise _error()
        return {"certified":bool(counts[0]),"samples":int(counts[1]),"levels":int(counts[2]),"unresolved":int(counts[3]),
                "minimum":out[:2].tolist(),"lower":out[2:].tolist()}
