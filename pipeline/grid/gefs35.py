# GEFS v12 reforecast, weekly 35-day runs (2000-2019) -> week 2, 3 and 4 ingredients for each map square.
# Usage: python gefs35.py YEAR OUTDIR     (runs on GitHub; writes OUTDIR/w35_YYYYMMDD.npz per run)
import sys, os, io, re, numpy as np, requests, eccodes, datetime as dt
from concurrent.futures import ThreadPoolExecutor
REF='https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast'
S=requests.Session(); S.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=64,max_retries=3))
CL,CO=np.load(os.path.join(os.path.dirname(__file__),'cells.npy'))
MEMS=['c00','p01','p02','p03','p04']
WIN={'wk2':(168,336),'wk3':(336,504),'wk4':(504,672)}
# name: (file stem, grib name, level, how to sum over the window)
V={'cape':('cape_sfc','CAPE','surface'),'hlcy':('hlcy_hgt','HLCY','3000-0 m above ground'),'acp':('acpcp_sfc','ACPCP','surface'),'ncp':('ncpcp_sfc','NCPCP','surface'),
   'apcp':('apcp_sfc','APCP','surface'),'tmin':('tmin_2m','TMIN','2 m above ground'),'tmax':('tmax_2m','TMAX','2 m above ground'),'q2':('spfh_2m','SPFH','2 m above ground'),'z5':('hgt_pres','HGT','500 mb')}
FEAT=['cape_mean','cape_max','hlcy_mean','cxh_mean','cxh_max','precip','conv_precip','tmin','tmax','q2','z500']
def get(url,rng=None):
    for k in range(5):
        try:
            r=S.get(url,headers={'Range':f'bytes={rng[0]}-{rng[1]}'} if rng else {},timeout=90)
            if r.status_code in(200,206): return r.content
            if r.status_code==404: return None
        except Exception: pass
    return None
def hour(desc):
    m=re.match(r'(\d+)-(\d+) hour',desc)
    if m: a,b=int(m.group(1)),int(m.group(2)); return b if b-a==6 else None      # 6-hour totals only (the archive also has 3-hour ones)
    m=re.match(r'(\d+) hour fcst',desc); return int(m.group(1)) if m else None
IDX={}
def cellmap(h):
    key=(eccodes.codes_get(h,'Ni'),eccodes.codes_get(h,'Nj'))
    if key not in IDX:
        la0=eccodes.codes_get(h,'latitudeOfFirstGridPointInDegrees'); lo0=eccodes.codes_get(h,'longitudeOfFirstGridPointInDegrees'); dj=eccodes.codes_get(h,'jDirectionIncrementInDegrees'); di=eccodes.codes_get(h,'iDirectionIncrementInDegrees')
        j=np.rint((la0-CL)/dj).astype(int); i=np.rint(((CO-lo0)%360)/di).astype(int)%key[0]; IDX[key]=j*key[0]+i
    return IDX[key]
def fetch(url,var,lev,h0,h1):
    """values at the map squares for every forecast hour in (h0,h1] -> {hour: array}"""
    t=get(url+'.idx')
    if t is None: return {}
    L=[l.split(':') for l in t.decode().strip().split('\n') if l]; sel=[]
    for i,p in enumerate(L):
        if p[3]==var and p[4]==lev:
            f=hour(p[5])
            if f is not None and h0<f<=h1: sel.append((f,int(p[1]),int(L[i+1][1])-1 if i+1<len(L) else None))
    if not sel: return {}
    out={}; groups=[]
    for f,s,e in sorted(sel,key=lambda x:x[1]):
        if groups and groups[-1][1] is not None and s==groups[-1][1]+1 and e is not None: groups[-1][1]=e; groups[-1][2].append(f)
        else: groups.append([s,e,[f]])
    for s,e,fs in groups:
        data=get(url,(s,e if e is not None else ''))
        if data is None: continue
        b=io.BytesIO(data)
        for f in fs:
            p=b.tell(); n=int.from_bytes(b.getvalue()[p+8:p+16],'big'); h=eccodes.codes_new_from_message(b.read(n))
            out[f]=eccodes.codes_get_values(h)[cellmap(h)].astype(np.float32); eccodes.codes_release(h)
    return out
def member(run,mem):
    ymd=run.strftime('%Y%m%d')+'00'; F={}
    def job(a):
        k,folder,h0,h1=a; stem,var,lev=V[k]
        if folder=='Days:1-10' and k=='z5': stem='hgt_pres_abv700mb'
        return k,fetch(f'{REF}/{run.year}/{ymd}/{mem}/{folder}/{stem}_{ymd}_{mem}.grib2',var,lev,h0,h1)
    jobs=[(k,'Days:1-10',162,240) for k in V]+[(k,'Days:10-35',240,672) for k in V]
    with ThreadPoolExecutor(12) as ex:
        for k,d in ex.map(job,jobs): F.setdefault(k,{}).update(d)
    out=np.full((len(WIN),len(CL),len(FEAT)),np.nan,np.float32)
    for wi,(a,b) in enumerate(WIN.values()):
        hs=[h for h in range(a+6,b+1,6)]
        g=lambda k:np.stack([F[k][h] for h in hs if h in F.get(k,{})]) if any(h in F.get(k,{}) for h in hs) else None
        cape,hl=g('cape'),g('hlcy')
        if cape is None or hl is None or len(cape)<len(hs)*.8: continue
        n=min(len(cape),len(hl)); cxh=cape[:n]*np.clip(hl[:n],0,None)/1e4
        pr=g('apcp'); acp,ncp=g('acp'),g('ncp')
        if acp is not None and ncp is not None: tot=acp.sum(0)+ncp.sum(0)
        else: tot=pr.sum(0) if pr is not None else np.full(len(CL),np.nan)
        cv=acp.sum(0) if acp is not None else np.full(len(CL),np.nan)
        T=lambda k,f: f(g(k),0)-273.15 if g(k) is not None else np.full(len(CL),np.nan)
        z=g('z5'); q=g('q2')
        out[wi]=np.column_stack([cape.mean(0),cape.max(0),hl.mean(0),cxh.mean(0),cxh.max(0),tot,cv,T('tmin',np.mean),T('tmax',np.mean),q.mean(0) if q is not None else np.nan,z.mean(0) if z is not None else np.nan])
    return out
def runs(year):
    d=dt.date(year,1,1)
    while d.year==year:
        if d.weekday()==2: yield d      # the 35-day runs are on Wednesdays
        d+=dt.timedelta(1)
if __name__=='__main__':
    year=int(sys.argv[1]); od=sys.argv[2]; os.makedirs(od,exist_ok=True); lim=int(sys.argv[3]) if len(sys.argv)>3 else 999
    for k,run in enumerate(runs(year)):
        if k>=lim: break
        fn=f'{od}/w35_{run:%Y%m%d}.npz'
        if os.path.exists(fn): continue
        if get(f'{REF}/{run.year}/{run:%Y%m%d}00/c00/Days:10-35/cape_sfc_{run:%Y%m%d}00_c00.grib2.idx') is None: print('no 35-day run',run,flush=True); continue
        M=[]
        for m in MEMS:
            try: M.append(member(run,m))
            except Exception as e: print('member failed',run,m,repr(e)[:120],flush=True)
        if not M: continue
        M=np.stack(M); np.savez_compressed(fn,mean=np.nanmean(M,0).astype(np.float16),sd=np.nanstd(M,0).astype(np.float16),n=len(M)); print('saved',run,len(M),flush=True)
