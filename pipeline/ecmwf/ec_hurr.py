import sys, os, numpy as np, datetime as dt
sys.path.insert(0,'/home/claude/ecmwf'); sys.path.insert(0,'/home/claude/hurr'); sys.path.insert(0,'/home/claude/grid')
import ecfeat as E, hfeat as HF, gridfeat as G
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
R=HF.R; NR,NCc=G.M5.shape
rr,cc=np.meshgrid(np.arange(NR),np.arange(NCc),indexing='ij')
REG=R[np.minimum(2*rr,R.shape[0]-1),np.minimum(2*cc,R.shape[1]-1)]
def ec_cycle(date,mem=0):
    want={('msl',''),('10u',''),('10v','')}
    st=sorted({s for L in range(1,8) for s in E.steps(L)})
    with ThreadPoolExecutor(6) as ex: D=dict(zip(st,ex.map(lambda s:E.fetch(date,s,want,mem),st)))
    out=np.full((7,len(HF.CI),4),np.nan,np.float32)
    for li,L in enumerate(range(1,8)):
        ss=E.steps(L)
        if any(D.get(s) is None or len(D[s])<3 for s in ss): continue
        p=np.stack([D[s][('msl','')] for s in ss]).min(0)/100; w=np.stack([np.hypot(D[s][('10u','')],D[s][('10v','')]) for s in ss]).max(0)
        for k,c in enumerate(HF.CI):
            r=REG==c
            if r.any(): out[li,k]=[p[r].min(),w[r].max(),(w[r]>=25).mean(),4*(w[r]>=33).sum()]
    return out
def one(d):
    for src in ('ec','gefs'):
        fn=f'/home/claude/ecmwf/hcyc/{d:%Y%m%d}_{src}.npy'
        if os.path.exists(fn): continue
        try: np.save(fn, ec_cycle(d) if src=='ec' else HF.live_cycle(d,'c00'))
        except Exception as e: print('fail',d,src,e,flush=True)
if __name__=='__main__':
    ds=[]
    for y in (2024,2025):
        d=dt.date(y,6,1)
        while d<=dt.date(y,11,30): ds.append(d); d+=dt.timedelta(2)
    n=0
    with ProcessPoolExecutor(2) as ex:
        for _ in ex.map(one,ds): 
            n+=1
            if n%20==0: print(n,len(ds),flush=True)
    print('done',flush=True)
