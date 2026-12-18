# Today's 00Z GEFS (5 members, the same ones as the 2000-2019 reforecast) -> week 2 ingredients for each map square, the same way the
# reforecast was summed (gefs35.py). Writes w35_live.npz: mean (4 windows: week 2, 3, 4, weeks 3-4; squares; ingredients) and the run date.
import sys, os, numpy as np, datetime as dt, functools
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import gefs35 as R
from concurrent.futures import ThreadPoolExecutor
OPS='https://noaa-gefs-pds.s3.amazonaws.com'
R.get=functools.lru_cache(maxsize=4096)(R.get)      # each file's index is read once
HMAX=int(os.environ.get('W35_HMAX','336'))      # week 2 ends at hour 336
A_={'tmin':'TMIN','tmax':'TMAX','z5':'HGT','apcp':'APCP'}; B_={'cape':'CAPE','hlcy':'HLCY','q2':'SPFH','acp':'ACPCP','ncp':'NCPCP'}
def member(run,mem):
    ymd=f'{run:%Y%m%d}'; F={}
    def job(a):
        k,h=a; sub,var=(('a',A_[k]) if k in A_ else ('b',B_[k])); lev=R.V[k][2]
        return k,R.fetch(f'{OPS}/gefs.{ymd}/00/atmos/pgrb2{sub}p5/ge{mem}.t00z.pgrb2{sub}.0p50.f{h:03d}',var,lev,h-1,h)
    with ThreadPoolExecutor(16) as ex:
        for k,d in ex.map(job,[(k,h) for h in range(168,HMAX+1,6) for k in list(A_)+list(B_)]): F.setdefault(k,{}).update(d)
    return F
def summarize(F):
    out=np.full((4,len(R.CL),len(R.FEAT)),np.nan,np.float32)
    for wi,(a,b) in enumerate(list(R.WIN.values())):
        if b>HMAX: continue
        hs=list(range(a+6,b+1,6)); g=lambda k:np.stack([F[k][h] for h in hs if h in F.get(k,{})]) if F.get(k) else None
        cape,hl,acp,ncp,z,q=g('cape'),g('hlcy'),g('acp'),g('ncp'),g('z5'),g('q2')
        if cape is None or len(cape)<len(hs)*.8: continue
        n=min(len(cape),len(hl)); cxh=cape[:n]*np.clip(hl[:n],0,None)/1e4
        out[wi]=np.column_stack([cape.mean(0),cape.max(0),hl.mean(0),cxh.mean(0),cxh.max(0),acp.sum(0)+ncp.sum(0),acp.sum(0),g('tmin').mean(0)-273.15,g('tmax').mean(0)-273.15,q.mean(0),z.mean(0)])
    out[3]=np.nanmean(out[1:3],0) if np.isfinite(out[1:3]).all() else np.nan
    return out
if __name__=='__main__':
    run=dt.date.fromisoformat(sys.argv[1]) if len(sys.argv)>1 else dt.datetime.utcnow().date()
    if R.get(f'{OPS}/gefs.{run:%Y%m%d}/00/atmos/pgrb2bp5/gep04.t00z.pgrb2b.0p50.f{HMAX:03d}.idx') is None: run-=dt.timedelta(1)
    M=[summarize(member(run,m)) for m in R.MEMS]; M=np.stack(M)
    np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)),'w35_live.npz'),mean=np.nanmean(M,0),run=str(run))
    print('w35 live',run,'week 2 ingredients ready:',bool(np.isfinite(M[:,0]).all()))
