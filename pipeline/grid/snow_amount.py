# Expected snow in inches for days 0-6 (24 hours from 12Z), with a low-to-high range, and a 7-day total. Writes snow_amount.npz.
# NOAA's National Blend of Models (07Z run) snow percentiles, plus the HRRR's own snow total for today, corrected with snow_model.pkl, which was learned from
# 244 forecasts over four winters (Nov 2022 - Apr 2026) against the NWS National Snowfall Analysis. Tested on winters left out: where an inch or more fell or was
# forecast, today's miss is 1.1-1.2 in (NOAA blend alone 1.4), tomorrow's 1.4 (1.5), day 7 2.1 (2.3). Amounts are averages over a map square about 30 miles wide.
import sys,os,datetime as dt,numpy as np,eccodes
for d in('gefs','grid','hrrr'): sys.path.insert(0,f'/home/claude/{d}')
import gridfeat as G,gefsfeat as g
from scipy import ndimage
from concurrent.futures import ThreadPoolExecutor
GD='/home/claude/grid/'; OUT=GD+'snow_amount.npz'; B='https://noaa-nbm-grib2-pds.s3.amazonaws.com'; PCT=(10,25,50,75,90); MAP={}
r_,c_=np.divmod(G.CELLS,G.M5.shape[1]); CL,CO=50-.5*r_,-125+.5*c_
def field(url,s,e,who):
    """average over each map square, in inches"""
    h=eccodes.codes_new_from_message(g.get(url,(s,e if e is not None else ''))); x=eccodes.codes_get_values(h)
    if eccodes.codes_get(h,'alternativeRowScanning'): x=x.reshape(-1,eccodes.codes_get(h,'Nx')).copy(); x[1::2]=x[1::2,::-1]; x=x.ravel()      # every other row is stored right to left
    if who not in MAP:
        la,lo=eccodes.codes_get_array(h,'latitudes'),(eccodes.codes_get_array(h,'longitudes')+180)%360-180; r=np.round((50-la)/.5).astype(int); c=np.round((lo+125)/.5).astype(int)
        ok=(r>=0)&(r<G.M5.shape[0])&(c>=0)&(c<G.M5.shape[1]); ix=-np.ones(G.M5.size,int); ix[G.CELLS]=np.arange(G.NC); m=np.full(la.shape,-1); m[ok]=ix[r[ok]*G.M5.shape[1]+c[ok]]; MAP[who]=m
    eccodes.codes_release(h); m=MAP[who]; w=(m>=0)&(x<90); return np.bincount(m[w],x[w],minlength=G.NC)/np.maximum(np.bincount(m[w],minlength=G.NC),1)*39.37
def idx(u):
    t=g.get(u+'.idx')
    if t is None: return []
    I=[l.split(':') for l in t.decode().strip().split('\n')]; return [(p[3],p[4],p[5],':'.join(p[6:]),int(p[1]),int(I[j+1][1])-1 if j+1<len(I) else None) for j,p in enumerate(I)]
def nbm(day):
    """(7 days, 5 percentiles, squares); None if the run is not out"""
    o=np.full((7,5,G.NC),np.nan,np.float32)
    def job(L):
        f=29+24*L; u=f'{B}/blend.{day:%Y%m%d}/07/core/blend.t07z.core.f{f:03d}.co.grib2'
        for v,l,d,x,s,e in idx(u):
            if v=='ASNOW' and l=='surface' and d.startswith(f'{f-24}-{f} hour acc@'):
                for q,k in enumerate(PCT):
                    if x.startswith(f'{k}% '): o[L,q]=field(u,s,e,'nbm')
    job(0)
    if not np.isfinite(o[0]).all(): return None
    with ThreadPoolExecutor(3) as ex: list(ex.map(job,range(1,7)))
    return o
def hrrr(day):
    """HRRR snow total for the 24 hours from 12Z: the 12Z run if it is out, else the 06Z run"""
    import hrrrfeat as HR
    def tot(c,f):
        u=f'{HR.BASE}/hrrr.{day:%Y%m%d}/conus/hrrr.t{c}z.wrfsfcf{f:02d}.grib2'
        for v,l,d,x,s,e in idx(u):
            if v=='ASNOW' and l=='surface' and d.startswith('0-'): return field(u,s,e,'hrrr')
    try:
        a=tot('12',24)
        if a is not None: return a,'12Z'
        a,b=tot('06',6),tot('06',30)
        if a is not None and b is not None: return np.maximum(b-a,0),'06Z'
    except Exception as e: print('snow: no HRRR',repr(e)[:80])
    return None,None
def nb(v):
    a=np.zeros(G.M5.shape,np.float32); w=a.copy(); a.ravel()[G.CELLS]=v; w.ravel()[G.CELLS]=1
    return ndimage.maximum_filter(a,3).ravel()[G.CELLS],(ndimage.uniform_filter(a,3)/np.maximum(ndimage.uniform_filter(w,3),.05)).ravel()[G.CELLS]
def feat(a,h,d,L):
    mx,me=nb(a[2]); m9,me9=nb(a[4]); t=2*np.pi*d.timetuple().tm_yday/365.25; n=G.NC; c=[*a,mx,me,m9,me9,CL,CO,np.full(n,np.cos(t)),np.full(n,np.sin(t)),np.full(n,L)]
    if h is not None: hx,hm=nb(h); c+=[h,hx,hm,(h+a[2])/2]
    return np.column_stack(c).astype(np.float32)
def main():
    import joblib
    if os.path.exists(OUT): os.remove(OUT)
    day=dt.date.fromisoformat(str(np.load(GD+'pred.npz',allow_pickle=True)['run'])); M=joblib.load(GD+'snow_model.pkl'); A=nbm(day); lag=0
    if A is None: A=nbm(day-dt.timedelta(1)); lag=1      # this morning's run is not out yet
    if A is None: print('snow amounts: National Blend not available'); return
    H,hr=hrrr(day); P=np.full((7,5,G.NC),np.nan,np.float32); W=np.zeros(G.NC,np.float32); n=0
    for i in range(7):
        L=i+lag; d=day+dt.timedelta(i)
        if L>6 or not np.isfinite(A[L]).all(): continue
        x=feat(A[L],None,d,L); on=A[L,4]>=.1; W+=np.where(on,np.maximum(M['mean'].predict(x),0),0); n+=1
        if i==0 and H is not None: x=feat(A[L],H,d,0); on=on|(H>=.1); K=M['hr']
        else: K=M['all']
        P[i]=np.where(on,np.sort(np.maximum(np.stack([k.predict(x) for k in K]),0),0),0)
    np.savez(OUT,run=str(day),p=P,week=W if n==7 else np.full(G.NC,np.nan)); print('snow amounts',day,'NBM lag',lag,'HRRR',hr,'most expected by day',[None if np.isnan(p).all() else round(float(p[2].max()),1) for p in P],'7-day max',round(float(np.nanmax(W)),1))
if __name__=='__main__': main()
