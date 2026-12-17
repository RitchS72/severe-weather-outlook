# Rain for days 0-6 (24 hours from 12Z): expected inches with a range, chance of 2 in or more somewhere in the area, chance of a flash flood report within 25 miles,
# and a 7-day total. Writes rain_amount.npz. Inputs: NOAA's National Blend of Models percentiles (06Z run), the HRRR's total and heaviest hour (today), rain already on
# the ground (Stage IV, last 10 days), and NOAA WPC's Excessive Rainfall Outlook (days 1-3). rain_model.pkl was learned from 503 forecasts, Nov 2022 - Dec 2026,
# against Stage IV measured rain and NCEI flash flood reports, and tested on years left out: it beat the National Blend's rain and WPC's outlook on every day tested.
import sys,os,json,datetime as dt,numpy as np,eccodes
for d in('gefs','grid','hrrr'): sys.path.insert(0,f'/home/claude/{d}')
import gridfeat as G,gefsfeat as g,requests
from scipy import ndimage
from concurrent.futures import ThreadPoolExecutor
GD='/home/claude/grid/'; OUT=GD+'rain_amount.npz'; B='https://noaa-nbm-grib2-pds.s3.amazonaws.com'; MAP={}
KEYS=('10% level','25% level','50% level','75% level','90% level','95% level','prob >25.4:','prob >50.8:','prob >76.2:')
r_,c_=np.divmod(G.CELLS,G.M5.shape[1]); CL,CO=50-.5*r_,-125+.5*c_; CF=np.load(GD+'ff_clim.npy').astype(np.float32) if os.path.exists(GD+'ff_clim.npy') else None
def decode(raw,who,lim=5000):
    h=eccodes.codes_new_from_message(raw); eccodes.codes_set(h,'missingValue',1e5); x=eccodes.codes_get_values(h)
    if eccodes.codes_get(h,'alternativeRowScanning'): x=x.reshape(-1,eccodes.codes_get(h,'Nx')).copy(); x[1::2]=x[1::2,::-1]; x=x.ravel()      # every other row is stored right to left
    if who not in MAP:
        la,lo=eccodes.codes_get_array(h,'latitudes'),(eccodes.codes_get_array(h,'longitudes')+180)%360-180; r=np.round((50-la)/.5).astype(int); c=np.round((lo+125)/.5).astype(int)
        ok=(r>=0)&(r<G.M5.shape[0])&(c>=0)&(c<G.M5.shape[1]); ix=-np.ones(G.M5.size,int); ix[G.CELLS]=np.arange(G.NC); m=np.full(la.shape,-1); m[ok]=ix[r[ok]*G.M5.shape[1]+c[ok]]; MAP[who]=m
    eccodes.codes_release(h); return x,(MAP[who]>=0)&(x<lim)
def two(x,w,who): m=MAP[who]; a=np.bincount(m[w],x[w],minlength=G.NC)/np.maximum(np.bincount(m[w],minlength=G.NC),1); o=np.zeros(G.NC); np.maximum.at(o,m[w],x[w]); return a,o
def idx(u):
    t=g.get(u+'.idx')
    if t is None: return []
    I=[l.split(':') for l in t.decode().strip().split('\n')]; return [(p[3],p[4],p[5],':'.join(p[6:]),int(p[1]),int(I[j+1][1])-1 if j+1<len(I) else '') for j,p in enumerate(I)]
def nbm(day,days=range(7),keys=range(9),cyc='06'):
    """the 06Z run is posted about 13:45Z; the 00Z run (about 07:30Z) has the same 12Z-12Z windows and stands in until then"""
    o=np.full((7,9,2,G.NC),np.nan,np.float32)
    def job(L):
        f=36-int(cyc)+24*L; u=f'{B}/blend.{day:%Y%m%d}/{cyc}/qmd/blend.t{cyc}z.qmd.f{f:03d}.co.grib2'
        for v,l,d,x,s,e in idx(u):
            if v=='APCP' and l=='surface' and d.startswith(f'{f-24}-{f} hour acc'):
                for k in keys:
                    if x.startswith(KEYS[k]) and not np.isfinite(o[L,k]).all(): o[L,k]=two(*decode(g.get(u,(s,e)),'nbm'),'nbm')
    days=list(days); job(days[0])
    if not np.isfinite(o[days[0],list(keys)]).all(): return None
    with ThreadPoolExecutor(3) as ex: list(ex.map(job,days[1:]))
    o[:,:6]/=25.4; return o
def hrrr(day):
    """total, highest point, heaviest hour (average, highest) for the 24 h from 12Z, inches: the 12Z run if it is out, else the 06Z run"""
    import hrrrfeat as HR
    for cyc,f0 in(('12',0),('06',6)):
        def hr(f):
            u=f'{HR.BASE}/hrrr.{day:%Y%m%d}/conus/hrrr.t{cyc}z.wrfsfcf{f:02d}.grib2'; r={}
            for v,l,d,x,s,e in idx(u):
                if v!='APCP' or l!='surface': continue
                if d.startswith(f'{f-1}-{f} hour'): r['h']=decode(g.get(u,(s,e)),'hrrr')
                if f in(f0,f0+24) and f and (d.startswith(f'0-{f} hour') or d.startswith('0-1 day') and f==24): r['t']=decode(g.get(u,(s,e)),'hrrr')
            return r
        try:
            last=hr(f0+24)
            if 't' not in last or 'h' not in last: continue
            with ThreadPoolExecutor(3) as ex: R=list(ex.map(hr,range(max(f0,1),f0+24)))
            H=[r for f,r in zip(range(max(f0,1),f0+24),R) if f>f0]+[last]
            if len(H)<24 or any('h' not in r for r in H): continue
            t=last['t'][0]-(R[0]['t'][0] if f0 else 0); w=last['h'][1]; a=two(np.maximum(t,0),w,'hrrr'); b=two(np.max([r['h'][0] for r in H],0),w,'hrrr'); return np.array([*a,*b],np.float32)/25.4,cyc+'Z'
        except Exception as e: print('rain: HRRR',cyc,repr(e)[:80])
    return None,None
def wet_ground(day):
    """measured rain in the last 3 and 10 days; the newest day, not posted yet before about 13Z, comes from yesterday's forecast"""
    def one(i):
        e=day-dt.timedelta(i-1)
        try:
            r=requests.get(f'https://mesonet.agron.iastate.edu/archive/data/{e:%Y/%m/%d}/stage4/ST4.{e:%Y%m%d}12.24h.grib',timeout=40)
            if r.status_code==200: return two(*decode(r.content,'st4',9e4),'st4')[0]/25.4
        except Exception: pass
    one(5); v=[one(i) for i in range(1,11)]
    if v[0] is None:
        try: v[0]=nbm(day-dt.timedelta(1),[0],[2])[0,2,0]
        except Exception: pass
    n=sum(x is not None for x in v); v=[np.zeros(G.NC) if x is None else np.nan_to_num(x) for x in v]; return np.sum(v[:3],0),np.sum(v,0),n
def outlook(day):
    """WPC Excessive Rainfall Outlook level (0 none, 1 marginal .. 4 high) for storm days 0, 1, 2"""
    from matplotlib.path import Path
    o=[np.zeros(G.NC,np.float32) for _ in range(3)]; seen=0; pts=np.column_stack([CO,CL])
    for l in range(4):
        try: J=requests.get(f'https://mapservices.weather.noaa.gov/vector/rest/services/hazards/wpc_precip_hazards/MapServer/{l}/query',params=dict(where='1=1',outFields='dn,start_time',f='geojson'),timeout=40).json()['features']; seen+=1
        except Exception as e: print('rain: outlook',l,repr(e)[:80]); continue
        for f in J:
            p=f['properties']; i=(dt.date.fromisoformat(str(p['start_time'])[:10])-day).days
            if not 0<=i<3 or not p.get('dn'): continue
            q=f['geometry']; q=q['coordinates'] if q['type']=='MultiPolygon' else [q['coordinates']]; a=np.zeros(G.NC,bool)
            for poly in q:
                for ring in poly: a^=Path(np.array(ring)[:,:2]).contains_points(pts)
            o[i]=np.maximum(o[i],a*float(p['dn']))
    return o,seen
def mxn(v): a=np.zeros(G.M5.shape,np.float32); a.ravel()[G.CELLS]=v; return ndimage.maximum_filter(a,3).ravel()[G.CELLS]
def feat(a,h,d,L,ante,ero):
    t=2*np.pi*d.timetuple().tm_yday/365.25; n=G.NC; c=[*a[:,0],*a[:,1],mxn(a[2,1]),mxn(a[4,1]),mxn(a[7,1]),ante[0],ante[1],np.log(CF[d.timetuple().tm_yday-1]+1e-4),CL,CO,np.full(n,np.cos(t)),np.full(n,np.sin(t)),np.full(n,L)]
    if ero is not None: c+=[ero,mxn(ero)]
    if h is not None: c+=[*h,mxn(h[1]),mxn(h[3])]
    return np.column_stack(c).astype(np.float32)
lgt=lambda p:np.log(np.clip(p,1e-5,1-1e-5)/(1-np.clip(p,1e-5,1-1e-5))); sg=lambda x:1/(1+np.exp(-x))
def lin(X):
    f=np.log1p(np.maximum(X[:,:18],0)*np.where(np.isin(np.arange(18)%9,(6,7,8)),1,10))
    return np.column_stack([f,np.log1p(X[:,18]),np.log1p(X[:,19]),X[:,20]/20,np.log1p(X[:,21]),np.log1p(X[:,22]),X[:,23],X[:,23]*np.log1p(X[:,20]),X[:,26],X[:,27],*(np.log1p(np.maximum(X[:,j],0)) for j in range(29,X.shape[1])),*([np.maximum(X[:,29]-1,0),np.maximum(X[:,29]-2,0)] if X.shape[1]>29 else [])])
def odds(M,X): return sg((lgt(M[0].predict_proba(X)[:,1])+lgt(M[1].predict_proba(lin(X))[:,1]))/2)
def main():
    import joblib
    if os.path.exists(OUT): os.remove(OUT)
    day=dt.date.fromisoformat(str(np.load(GD+'pred.npz',allow_pickle=True)['run'])); lag=0; cyc='06'; A=nbm(day) if idx(f'{B}/blend.{day:%Y%m%d}/06/qmd/blend.t06z.qmd.f174.co.grib2') else None
    if A is None and idx(f'{B}/blend.{day:%Y%m%d}/00/qmd/blend.t00z.qmd.f180.co.grib2'): cyc='00'; A=nbm(day,cyc='00')
    if A is None: cyc='06'; A=nbm(day-dt.timedelta(1)); lag=1      # no run from today yet
    if A is None: print('rain amounts: National Blend not available'); return
    MD=joblib.load(GD+'rain_model.pkl'); H,hr=hrrr(day); a3,a10,n=wet_ground(day); E,seen=outlook(day); R=np.full((7,3,G.NC),np.nan,np.float32); HV=np.full((7,G.NC),np.nan,np.float32); FF=HV.copy(); W=np.zeros(G.NC,np.float32); got=0
    for i in range(7):
        L=i+lag; d=day+dt.timedelta(i)
        if L>6 or not np.isfinite(A[L]).all(): continue
        use=i<3 and seen==4; k='L0' if i==0 and H is not None and use else ('L1','L1','L2')[i] if use else 'L3'; Lf={'L0':0,'L1':1,'L2':2}.get(k,max(L,3))
        x=feat(A[L],H if k=='L0' else None,d,Lf,(a3,a10),E[i] if use else None); M=MD[k]; wet=(x[:,4]>=.02)|(x[:,13]>=.1)
        R[i]=np.sort(np.maximum(np.stack([m.predict(x) for m in M['q']]),0),0)*wet; HV[i]=odds(M['heavy'],x); FF[i]=odds(M['flash'],x); W+=np.maximum(M['mean'].predict(x),0)*wet; got+=1
    np.savez(OUT,run=str(day),p=R,heavy=HV,flash=FF,week=W if got==7 else np.full(G.NC,np.nan))
    f=lambda v,s:[None if np.isnan(x).all() else round(float(x.max())*s,1) for x in v]; print('rain',day,'NBM',cyc+'Z lag',lag,'HRRR',hr,'ground days',n,'outlooks',seen,'| most expected in',f(R[:,1],1),'| 2in+ odds',f(HV,100),'| flash flood odds',f(FF,100),'| 7-day max',round(float(np.nanmax(W)),1))
if __name__=='__main__': main()
