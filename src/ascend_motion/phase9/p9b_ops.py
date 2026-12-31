import triton
import triton.language as tl

@triton.jit
def _p9_traces(WV,WA,WJ,EV,EA,EJ,TV,TA,TJ,P,H:tl.constexpr,D:tl.constexpr,N:tl.constexpr):
    i=tl.program_id(0)*128+tl.arange(0,128)
    m=i<N
    d=i%D
    h=(i//D)%H
    s=i//(H*D)
    wv=tl.load(WV+i,m,0.0)
    wa=tl.load(WA+i,m,0.0)
    wj=tl.load(WJ+d)
    tl.store(TV+i,wv*tl.load(EV+h),m)
    tl.store(TA+i,wa*tl.load(EA+h),m)
    tl.store(TJ+i,wj*tl.load(EJ+h),m)
    off=(s*D+d)*(3*H)+h
    tl.store(P+off,wv,m)
    tl.store(P+off+H,wa,m)
    tl.store(P+off+2*H,wj,m)

@triton.jit
def _p9_select(S,OK,G,DUR,CNT,PE,RE,IDX,WIN,OC,OD,OP,OROT,META,LOW:tl.constexpr,HIGH:tl.constexpr):
    i=tl.arange(0,4)
    g=tl.load(G+i).to(tl.int32)
    valid=(tl.load(S+i)!=0)&(tl.load(OK+g)!=0)
    ds=tl.load(DUR+i)
    clean=tl.where(valid,ds,float("inf"))
    best=tl.min(clean,0)
    use=valid & (((i==0)&(clean<=best*1.15))|(clean==best))
    hit=tl.max(valid.to(tl.int32),0)>0
    k=tl.where(hit,tl.min(tl.where(use,i,4),0),0)
    gk=tl.load(G+k).to(tl.int32)
    dur=tl.load(DUR+k)
    n=tl.load(CNT+k)
    pe=tl.load(PE+gk)
    re=tl.load(RE+gk)
    need=(hit==0)&(dur>=LOW)&(dur<HIGH)
    tl.store(IDX,k)
    tl.store(WIN,hit)
    tl.store(OC,n)
    tl.store(OD,dur)
    tl.store(OP,pe)
    tl.store(OROT,re)
    tl.store(META,hit.to(tl.float32))
    tl.store(META+1,n.to(tl.float32))
    tl.store(META+2,dur)
    tl.store(META+8,need.to(tl.float32))
    tl.store(META+9,pe)
    tl.store(META+10,re)
    tl.store(META+11,k.to(tl.float32))
