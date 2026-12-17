# Past forecasts for the temperature and nor'easter studies (never touches the live map).
# temp: GEFS daily highs/lows as the live map makes them (11 members) + National Blend of Models highs/lows, per map square, days 0-9
# nor: GEFS members c00,p01-p05 over the East: 6-hourly sea-level pressure and 10 m wind (1 degree), daily precipitation, cold precipitation, temperature (0.5 degree)
import sys,os,time,datetime as dt,numpy as np,eccodes
for d in('grid','gefs','hrrr'): sys.path.insert(0,f'/home/claude/{d}')
import gridfeat as G,gefsfeat as g
from concurrent.futures import ThreadPoolExecutor
def val(url,s,e,full=False):
    h=eccodes.codes_new_from_message(g.get(url,(s,e if e is not None else ''))); a=eccodes.codes_get_values(h)
    if eccodes.codes_get(h,'alternativeRowScanning'): a=a.reshape(-1,eccodes.codes_get(h,'Nx')).copy(); a[1::2]=a[1::2,::-1]; a=a.ravel()      # every other row is stored right to left
    if full: r=(a,h); return r
    a=a.reshape(eccodes.codes_get(h,'Nj'),eccodes.codes_get(h,'Ni')); eccodes.codes_release(h); return a
NM=None
def nbm_map(h):
    global NM
    la,lo=eccodes.codes_get_array(h,'latitudes'),(eccodes.codes_get_array(h,'longitudes')+180)%360-180; r=np.round((50-la)/.5).astype(int); c=np.round((lo+125)/.5).astype(int)
    ok=(r>=0)&(r<G.M5.shape[0])&(c>=0)&(c<G.M5.shape[1]); ix=-np.ones(G.M5.size,int); ix[G.CELLS]=np.arange(G.NC); NM=np.full(la.shape,-1); NM[ok]=ix[r[ok]*G.M5.shape[1]+c[ok]]
def nbt(d): return temp(d,0)
def temp(d,gefs=1):
    ymd=d.strftime('%Y%m%d'); MEM=(['c00']+[f'p{i:02d}' for i in range(1,11)]) if gefs else []; K=10
    nd={'tmax':sorted({f for L in range(1,K+1) for f in(24*L-6,24*L)}),'tmin':sorted({f for L in range(1,K+1) for f in(max(6,24*L-18),max(12,24*L-12))})}; LV={'tmax':'TMAX','tmin':'TMIN'}
    def job(a):
        m,f=a; b=f'{g.LIVE}/gefs.{ymd}/00/atmos/pgrb2sp25/ge{m}.t00z.pgrb2s.0p25.f{f:03d}'; t=g.get(b+'.idx'); o={}
        if t is None: return a,o
        for v,l,desc,s,e in g.parse_idx(t.decode()):
            for k in LV:
                if v==LV[k] and l=='2 m above ground' and f in nd[k] and g.fhr_of(desc)==f: o[k]=G.to05(*g.crop(val(b,s,e)),G.HOW[k]).ravel()[G.CELLS]-273.15
        return a,o
    with ThreadPoolExecutor(12) as ex: R=dict(ex.map(job,[(m,f) for m in MEM for f in sorted(set(nd['tmax'])|set(nd['tmin']))]))
    out={k:np.full((len(MEM),K,G.NC),np.nan,np.float32) for k in LV}
    for i,m in enumerate(MEM):
        for L in range(1,K+1):
            try: out['tmax'][i,L-1]=np.maximum(R[m,24*L-6]['tmax'],R[m,24*L]['tmax'])
            except KeyError: pass
            try: out['tmin'][i,L-1]=np.minimum(R[m,max(6,24*L-18)]['tmin'],R[m,max(12,24*L-12)]['tmin'])
            except KeyError: pass
    nb={k:np.full((K,G.NC),np.nan,np.float32) for k in LV}; B='https://noaa-nbm-grib2-pds.s3.amazonaws.com'
    def nj(a):
        k,i=a; f=(17 if k=='tmax' else 5)+24*i; u=f'{B}/blend.{ymd}/07/core/blend.t07z.core.f{f:03d}.co.grib2'; t=g.get(u+'.idx')
        if t is None: return a,None
        L=[l.split(':') for l in t.decode().strip().split('\n')]
        for j,p in enumerate(L):
            if p[3]==LV[k] and p[4]=='2 m above ground' and not ''.join(p[6:]).strip() : 
                x,h=val(u,int(p[1]),int(L[j+1][1])-1 if j+1<len(L) else None,True)
                if NM is None: nbm_map(h)
                eccodes.codes_release(h); w=(NM>=0)&(x<9000)&(x>150); return a,(np.bincount(NM[w],x[w],minlength=G.NC)/np.maximum(np.bincount(NM[w],minlength=G.NC),1)-273.15)
        return a,None
    J=[(k,i) for k in LV for i in range(K) if not(k=='tmin' and i==0)]; first=nj(J[0])
    with ThreadPoolExecutor(3) as ex:
        for (k,i),v in [first]+list(ex.map(nj,J[1:])):
            if v is not None: nb[k][i]=v
    if not gefs: return dict(bx=nb['tmax'],bn=nb['tmin'])
    return dict(gx=np.nanmean(out['tmax'],0).astype(np.float32),gn=np.nanmean(out['tmin'],0).astype(np.float32),gxs=np.nanstd(out['tmax'],0).astype(np.float16),gns=np.nanstd(out['tmin'],0).astype(np.float16),bx=nb['tmax'],bn=nb['tmin'])
E_=(52,24,-93,-55)      # lat north, south, lon west, east
def nor(d):
    ymd=d.strftime('%Y%m%d'); MEM=['c00']+[f'p{i:02d}' for i in range(1,6)]; ST=list(range(6,205,6)); V={('PRMSL','mean sea level'):'p',('UGRD','10 m above ground'):'u',('VGRD','10 m above ground'):'v',('APCP','surface'):'a',('TMP','2 m above ground'):'t',('TMP','850 mb'):'T8',('UGRD','850 mb'):'U8',('VGRD','850 mb'):'V8',('RH','850 mb'):'R8',('TMP','700 mb'):'T7'}
    r0=int((90-E_[0])*2); r1=int((90-E_[1])*2)+1; c0=int((E_[2]+360)*2); c1=int((E_[3]+360)*2)+1
    def job(a):
        m,f=a; b=f'{g.LIVE}/gefs.{ymd}/00/atmos/pgrb2ap5/ge{m}.t00z.pgrb2a.0p50.f{f:03d}'; t=g.get(b+'.idx'); o={}
        if t is None: return a,o
        for v,l,desc,s,e in g.parse_idx(t.decode()):
            k=V.get((v,l))
            if k and k not in o: o[k]=val(b,s,e)[r0:r1,c0:c1].astype(np.float32)
        return a,o
    with ThreadPoolExecutor(12) as ex: R=dict(ex.map(job,[(m,f) for m in MEM for f in ST]))
    n=(len(MEM),len(ST)); P=np.full(n+(29,39),np.nan,np.float32); U=P.copy(); W=P.copy(); X8={k:np.full(n+(9,20),np.nan,np.float32) for k in('T8','U8','V8','R8','T7')}; D=np.full((len(MEM),8,3,57,77),np.nan,np.float32)
    for i,m in enumerate(MEM):
        for j,f in enumerate(ST):
            o=R[m,f]
            if 'p' in o: P[i,j]=o['p'][::2,::2]/100
            for k in X8:
                if k in o: X8[k][i,j]=o[k][6:23:2,0:39:2]
            if 'u' in o: U[i,j]=o['u'][::2,::2]; W[i,j]=o['v'][::2,::2]
        for L in range(8):      # storm day 12Z-12Z: steps 24L+18..24L+36
            s=[24*L+18,24*L+24,24*L+30,24*L+36]
            if all('a' in R.get((m,f),{}) and 't' in R[m,f] for f in s): a=np.stack([R[m,f]['a'] for f in s]); t=np.stack([R[m,f]['t'] for f in s]); D[i,L]=a.sum(0),(a*(t<273.65)).sum(0),t.mean(0)-273.15
    return dict(p=np.round((P-1000)*20).astype(np.float32).astype(np.int16) if np.isfinite(P).all() else P,u=U.astype(np.float16),v=W.astype(np.float16),d=D.astype(np.float16),**{k:v.astype(np.float16) for k,v in X8.items()})
PCT=(10,25,50,75,90)
def amt(d):
    """snow amount in inches: National Blend percentiles for 24 h ending 12Z, days 0-6, average over each map square"""
    B='https://noaa-nbm-grib2-pds.s3.amazonaws.com'; o=np.full((7,len(PCT),G.NC),np.nan,np.float32)
    def job(a):
        L,f=a; u=f'{B}/blend.{d:%Y%m%d}/07/core/blend.t07z.core.f{f:03d}.co.grib2'; t=g.get(u+'.idx'); r=[]
        if t is None: return r
        I=[l.split(':') for l in t.decode().strip().split('\n')]
        for j,p in enumerate(I):
            if p[3]=='ASNOW' and p[4]=='surface' and p[5].startswith(f'{f-24}-{f} hour acc@'):
                for q,k in enumerate(PCT):
                    if p[6].startswith(f'{k}% '):
                        x,h=val(u,int(p[1]),int(I[j+1][1])-1 if j+1<len(I) else None,True)
                        if NM is None: nbm_map(h)
                        eccodes.codes_release(h); w=(NM>=0)&(x<90); r.append((L,q,np.bincount(NM[w],x[w],minlength=G.NC)/np.maximum(np.bincount(NM[w],minlength=G.NC),1)*39.37))
        return r
    J=[(L,29+24*L) for L in range(7)]; R=[job(J[0])]
    with ThreadPoolExecutor(3) as ex: R+=list(ex.map(job,J[1:]))
    for r in R:
        for L,q,v in r: o[L,q]=v
    return dict(a=o.astype(np.float16))
RP=('10% level','25% level','50% level','75% level','90% level','95% level','99% level'); RT=('prob >25.4:','prob >50.8:','prob >76.2:')
HM=None
def hmap(h):
    global HM
    la,lo=eccodes.codes_get_array(h,'latitudes'),(eccodes.codes_get_array(h,'longitudes')+180)%360-180; r=np.round((50-la)/.5).astype(int); c=np.round((lo+125)/.5).astype(int)
    ok=(r>=0)&(r<G.M5.shape[0])&(c>=0)&(c<G.M5.shape[1]); ix=-np.ones(G.M5.size,int); ix[G.CELLS]=np.arange(G.NC); HM=np.full(la.shape,-1); HM[ok]=ix[r[ok]*G.M5.shape[1]+c[ok]]
def two(M,x):
    w=(M>=0)&(x<5000); m=np.bincount(M[w],x[w],minlength=G.NC)/np.maximum(np.bincount(M[w],minlength=G.NC),1); o=np.zeros(G.NC); np.maximum.at(o,M[w],x[w]); return m,o
def rain(d):
    """24 h rain from 12Z: National Blend 06Z percentiles (average and highest point per square, mm) and odds of 1, 2, 3 in, days 0-6; HRRR 12Z run: total, highest point, heaviest hour"""
    B='https://noaa-nbm-grib2-pds.s3.amazonaws.com'; K=RP+RT; o=np.full((7,len(K),2,G.NC),np.nan,np.float32)
    def job(L):
        f=30+24*L; u=f'{B}/blend.{d:%Y%m%d}/06/qmd/blend.t06z.qmd.f{f:03d}.co.grib2'; t=g.get(u+'.idx')
        if t is None: return
        I=[l.split(':') for l in t.decode().strip().split('\n')]
        for j,p in enumerate(I):
            if p[3]=='APCP' and p[4]=='surface' and p[5].startswith(f'{f-24}-{f} hour acc'):
                q=':'.join(p[6:])
                for k,n in enumerate(K):
                    if q.startswith(n) and not np.isfinite(o[L,k]).all():
                        x,h=val(u,int(p[1]),int(I[j+1][1])-1 if j+1<len(I) else None,True)
                        if NM is None: nbm_map(h)
                        eccodes.codes_release(h); o[L,k]=two(NM,x)
    job(0)
    with ThreadPoolExecutor(3) as ex: list(ex.map(job,range(1,7)))
    h=np.full((4,G.NC),np.nan,np.float32)
    def hr(f):
        u=f'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d:%Y%m%d}/conus/hrrr.t12z.wrfsfcf{f:02d}.grib2'; t=g.get(u+'.idx'); r={}
        if t is None: return r
        I=[l.split(':') for l in t.decode().strip().split('\n')]
        for j,p in enumerate(I):
            if p[3]=='APCP' and (p[5].startswith(f'{f-1}-{f} hour') or f==24 and (p[5].startswith('0-24 hour') or p[5].startswith('0-1 day'))):
                x,e=val(u,int(p[1]),int(I[j+1][1])-1 if j+1<len(I) else None,True)
                if HM is None: hmap(e)
                eccodes.codes_release(e); r['t' if p[5][:2]=='0-' and f>1 else 'h']=x.astype(np.float32)
        return r
    R=[hr(24)]
    with ThreadPoolExecutor(3) as ex: R+=list(ex.map(hr,range(1,24)))
    H=[r['h'] for r in R if 'h' in r]
    if len(H)==24 and 't' in R[0]: h[0],h[1]=two(HM,R[0]['t']); h[2],h[3]=two(HM,np.max(H,0))
    return dict(a=o.astype(np.float16),h=h.astype(np.float16))
if __name__=='__main__':
    mode,a,n,st,O=sys.argv[1],dt.date.fromisoformat(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; os.makedirs(O,exist_ok=True)
    for i in range(n):
        d=a+dt.timedelta(i*st); t0=time.time()
        for _ in range(3):
            try: x=globals()[mode](d); np.savez_compressed(f'{O}/{mode}_{d}.npz',**x); print(d,round(time.time()-t0),'s',{k:round(float(np.isfinite(v).mean()),2) for k,v in x.items()},flush=True); break
            except Exception as e: print('retry',d,repr(e)[:200],flush=True); time.sleep(5)
