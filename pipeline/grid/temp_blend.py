# Daily highs and lows for days 0-9: GEFS blended with NOAA's National Blend of Models (NBM, 07Z run), each corrected for its usual local miss.
# Settings (temp_fix.npz) learned from 304 forecasts, June 2024 - Nov 2026, against NOAA's official nClimGrid-Daily temperatures. On Dec 2025 - Nov 2026,
# which the test version had not seen, today's high missed by 1.9 F on average instead of 2.7 F. Writes temp_blend.npz. If NBM can't be read, GEFS alone is used.
import sys,datetime as dt,numpy as np,eccodes
for d in('gefs','grid'): sys.path.insert(0,f'/home/claude/{d}')
import gridfeat as G,gefsfeat as g
from concurrent.futures import ThreadPoolExecutor
GD='/home/claude/grid/'; B='https://noaa-nbm-grib2-pds.s3.amazonaws.com'; V={'tmax':('TMAX',17),'tmin':('TMIN',5)}; CM=None
def field(url,s,e):
    global CM
    h=eccodes.codes_new_from_message(g.get(url,(s,e if e is not None else ''))); x=eccodes.codes_get_values(h); nx=eccodes.codes_get(h,'Nx')
    if eccodes.codes_get(h,'alternativeRowScanning'): x=x.reshape(-1,nx).copy(); x[1::2]=x[1::2,::-1]; x=x.ravel()      # every other row is stored right to left
    if CM is None:
        la,lo=eccodes.codes_get_array(h,'latitudes'),(eccodes.codes_get_array(h,'longitudes')+180)%360-180; r=np.round((50-la)/.5).astype(int); c=np.round((lo+125)/.5).astype(int)
        ok=(r>=0)&(r<G.M5.shape[0])&(c>=0)&(c<G.M5.shape[1]); ix=-np.ones(G.M5.size,int); ix[G.CELLS]=np.arange(G.NC); m=np.full(la.shape,-1); m[ok]=ix[r[ok]*G.M5.shape[1]+c[ok]]; CM=m
    eccodes.codes_release(h); w=(CM>=0)&(x>150)&(x<400); n=np.bincount(CM[w],minlength=G.NC); return np.where(n>0,np.bincount(CM[w],x[w],minlength=G.NC)/np.maximum(n,1)-273.15,np.nan)
def nbm(day):
    """{(kind, day index): temperature C}; index 0 = the day of the run"""
    def job(a):
        k,i=a; f=V[k][1]+24*i; u=f'{B}/blend.{day:%Y%m%d}/07/core/blend.t07z.core.f{f:03d}.co.grib2'; t=g.get(u+'.idx')
        if t is None: return a,None
        L=[l.split(':') for l in t.decode().strip().split('\n')]
        for j,p in enumerate(L):
            if p[3]==V[k][0] and p[4]=='2 m above ground' and not ''.join(p[6:]).strip(): return a,field(u,int(p[1]),int(L[j+1][1])-1 if j+1<len(L) else None)
        return a,None
    J=[(k,i) for k in V for i in range(10) if not(k=='tmin' and i==0)]; first=job(J[0])
    if first[1] is None: return {}
    with ThreadPoolExecutor(3) as ex: return {a:v for a,v in [first]+list(ex.map(job,J[1:])) if v is not None and np.isfinite(v).all()}
def main():
    P=np.load(GD+'pred.npz',allow_pickle=True); F=np.load(GD+'temp_fix.npz'); run=dt.date.fromisoformat(str(P['run'])); N=nbm(run); lag=0
    if not N: N=nbm(run-dt.timedelta(1)); lag=1      # this morning's run is not out yet
    out={}; used=0
    for k in V:
        T=P[k].astype(np.float64).copy()
        for i in range(min(10,len(T))):
            a=2*np.pi*(run+dt.timedelta(i)).timetuple().tm_yday/365.25; h=np.array([1,np.sin(a),np.cos(a)]); gf=T[i]+np.tensordot(h,F[k+'_cg'][i].astype(float),1); j=i+lag; b=N.get((k,j)) if j<10 else None
            if b is not None: w=float(F[k+'_w'][j]); gf=w*(b+np.tensordot(h,F[k+'_cb'][j].astype(float),1))+(1-w)*gf; used+=1
            T[i]=gf
        out[k]=T.astype(np.float32)
    bad=out['tmin']>out['tmax']-.5; out['tmin']=np.where(bad,out['tmax']-.5,out['tmin'])
    np.savez(GD+'temp_blend.npz',run=str(run),nbm=used,**out); print('temperature blend',run,'National Blend days used',used,'run lag',lag,'mean high F',np.round(out['tmax'].mean(1)*1.8+32)[:8])
if __name__=='__main__': main()
