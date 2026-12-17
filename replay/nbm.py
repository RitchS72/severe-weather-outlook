# National Blend of Models (NOAA), 07 UTC run: 24-hour snow and ice odds and gusts for storm day 1 (12Z-12Z) and day 2, averaged and peaked per map square
import sys,os,time,datetime as dt,numpy as np,eccodes
for d in('grid','gefs','hrrr'): sys.path.insert(0,f'/home/claude/{d}')
import gridfeat as G,gefsfeat as g
from concurrent.futures import ThreadPoolExecutor
B='https://noaa-nbm-grib2-pds.s3.amazonaws.com'; SN=['0.0254','0.1016','0.1524','0.2032','0.3048','0.4572']; IC=['0.254','2.54','6.35','12.7']
NAMES=[f'sn{x}_{a}' for x in SN for a in('mean','max')]+[f'ic{x}_{a}' for x in IC for a in('mean','max')]+['gust_mean','gust_max']
CM=None; N=None
def idx(txt):
    L=[l.split(':') for l in txt.strip().split('\n') if l]
    return [(p[3],p[4],':'.join(p[5:]).rstrip(':'),int(p[1]),int(L[i+1][1])-1 if i+1<len(L) else None) for i,p in enumerate(L)]
def setup(h):
    global CM,N
    la,lo=eccodes.codes_get_array(h,'latitudes'),(eccodes.codes_get_array(h,'longitudes')+180)%360-180; r=np.round((50-la)/.5).astype(int); c=np.round((lo+125)/.5).astype(int)
    ok=(r>=0)&(r<G.M5.shape[0])&(c>=0)&(c<G.M5.shape[1]); idx=-np.ones(G.M5.size,int); idx[G.CELLS]=np.arange(G.NC); CM=np.full(la.shape,-1); CM[ok]=idx[r[ok]*G.M5.shape[1]+c[ok]]; N=np.maximum(np.bincount(CM[CM>=0],minlength=G.NC),1)
def agg(x):
    k=(CM>=0)&(x<9000); m=np.bincount(CM[k],x[k],minlength=G.NC)/N; o=np.zeros(G.NC); np.maximum.at(o,CM[k],x[k]); return m,o
def field(url,s,e):
    h=eccodes.codes_new_from_message(g.get(url,(s,e if e is not None else '')))
    if CM is None: setup(h)
    eccodes.codes_set(h,'missingValue',9999); x=eccodes.codes_get_values(h)
    if eccodes.codes_get(h,'alternativeRowScanning'): x=x.reshape(-1,eccodes.codes_get(h,'Nx')).copy(); x[1::2]=x[1::2,::-1]; x=x.ravel()      # every other row is stored right to left
    eccodes.codes_release(h); return agg(x)
def day(d,cyc=7):
    out=np.full((2,G.NC,len(NAMES)),np.nan,np.float32)
    for L,f1 in((0,29),(1,53)):
        J=[]; u=lambda f:f'{B}/blend.{d:%Y%m%d}/{cyc:02d}/core/blend.t{cyc:02d}z.core.f{f:03d}.co.grib2'; t=g.get(u(f1)+'.idx')
        if t is None: continue
        for v,l,desc,s,e in idx(t.decode()):
            for nm,T,off in(('ASNOW',SN,0),('FICEAC',IC,2*len(SN))):
                if v==nm and l=='surface' and desc.startswith(f'{f1-24}-{f1} hour acc'):
                    for k,x in enumerate(T):
                        if f':prob >{x}:' in ':'+desc+':': J.append((off+2*k,u(f1),s,e))
        GU=[]
        for f in range(f1-21,f1+1,6 if L else 3):
            t=g.get(u(f)+'.idx')
            if t is None: continue
            for v,l,desc,s,e in idx(t.decode()):
                if v=='GUST' and l=='10 m above ground' and desc==f'{f} hour fcst': GU.append((u(f),s,e)); break
        if CM is None and J: field(*J[0][1:])
        with ThreadPoolExecutor(4) as ex:
            for (k,*_),(m,o) in zip(J,ex.map(lambda j:field(*j[1:]),J)): out[L,:,k]=m; out[L,:,k+1]=o
            q=list(ex.map(lambda a:field(*a),GU))
        if q: out[L,:,-2]=np.max([m for m,_ in q],0); out[L,:,-1]=np.max([o for _,o in q],0)
    return out
if __name__=='__main__':
    a,b=(dt.date.fromisoformat(x) for x in sys.argv[1:3]); O=sys.argv[3]; os.makedirs(O,exist_ok=True)
    for i in range((b-a).days+1):
        d=a+dt.timedelta(i); t0=time.time()
        for _ in range(3):
            try: x=day(d); np.savez_compressed(f'{O}/{d}.npz',x=x.astype(np.float16)); print(d,round(time.time()-t0),'s have',np.isfinite(x).any(1).sum(1).tolist(),flush=True); break
            except Exception as e: print('retry',d,repr(e)[:150],flush=True); time.sleep(5)
