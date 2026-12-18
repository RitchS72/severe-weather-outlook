# Today's 00Z GEFS control run -> storm-day ingredients for days 1-6 after the run, made the same way as the 2000-2019 reforecast (gefsday.py).
# Writes gday_live.npz: x (6 leads = storm days 1..6 after the run date, squares, ingredients), run.
import sys, os, numpy as np, datetime as dt, functools
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import gefs35 as R, gefsday as G
from concurrent.futures import ThreadPoolExecutor
OPS='https://noaa-gefs-pds.s3.amazonaws.com'; R.get=functools.lru_cache(maxsize=8192)(R.get)
A_={'u10','v10','u5','v5','u8','v8','t2','t8','apcp'}
def one(run):
    ymd=f'{run:%Y%m%d}'; F={}
    def job(a):
        k,h=a; stem,var,lev=G.V[k]; sub='a' if k in A_ else 'b'
        return k,R.fetch(f'{OPS}/gefs.{ymd}/00/atmos/pgrb2{sub}p5/gec00.t00z.pgrb2{sub}.0p50.f{h:03d}',var,lev,h-1,h)
    hs=sorted({h for L in G.LEADS for h in G.steps(L)})
    with ThreadPoolExecutor(16) as ex:
        for k,d in ex.map(job,[(k,h) for h in hs for k in G.V]): F.setdefault(k,{}).update(d)
    return F
if __name__=='__main__':
    run=dt.date.fromisoformat(sys.argv[1]) if len(sys.argv)>1 else dt.datetime.utcnow().date()
    F=one(run)
    # same sums as gefsday.one, written out so both stay identical
    src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'gefsday.py')).read(); body=src[src.index('    out=np.full((len(LEADS)'):src.index('    return out')+len('    return out')]
    ns=dict(np=np,LEADS=G.LEADS,CL=R.CL,FEAT=G.FEAT,steps=G.steps,F=F); exec('def summed():\n'+body,ns); X=ns['summed']()
    np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)),'gday_live.npz'),x=X,run=str(run)); print('gday live',run,'leads ready',int(np.isfinite(X[:,:,0]).all(1).sum()))
