# GEFS -> state x lead-day features. Works for reforecast (AWS retrospective) and live (AWS pds).
import re, io, numpy as np, requests, eccodes, datetime as dt
from concurrent.futures import ThreadPoolExecutor
S=requests.Session(); S.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=32,max_retries=3))
MK={r:dict(np.load(f'/home/claude/gefs/mask_{r}.npz')) for r in (0.25,0.5)}
for r,m in MK.items():
    M=m['M'].ravel(); o=np.argsort(M,kind='stable'); o=o[M[o]>=0]; ms=M[o]
    m['ord']=o; m['starts']=np.searchsorted(ms,np.arange(48)); m['cnt']=np.bincount(ms,minlength=48)
LEADS=list(range(1,16))
def steps(L): return [24*L-6,24*L,24*L+6,24*L+12]
NEED=sorted({f for L in LEADS for f in steps(L)})
FEAT=['cape_max','cape_mean','hlcy_max','hlcy_mean','cxh_max','gust_max','gust_mean','apcp_max','apcp_mean','pwat_max','t2_mean','t2_min','snowgain_max','snowgain_mean','shear_max','shear_mean','cxs_max','coldp_mean','coldp_max']
NF=len(FEAT)
def get(url,rng=None):
    for k in range(4):
        try:
            r=S.get(url,headers={'Range':f'bytes={rng[0]}-{rng[1]}'} if rng else {},timeout=60)
            if r.status_code in (200,206): return r.content
            if r.status_code==404: return None
        except Exception: pass
    raise RuntimeError('fetch failed '+url)
def parse_idx(txt):
    L=[l.split(':') for l in txt.strip().split('\n') if l]
    out=[]
    for i,p in enumerate(L):
        start=int(p[1]); end=int(L[i+1][1])-1 if i+1<len(L) else None
        out.append((p[3],p[4],p[5],start,end))
    return out
def fhr_of(desc):
    m=re.match(r'(\d+)-(\d+) hour',desc)
    if m: a,b=int(m.group(1)),int(m.group(2)); return b if b-a==6 and b%6==0 else None
    m=re.match(r'(\d+) hour fcst',desc)
    return int(m.group(1)) if m else None
def pick(idx,var,level):
    sel={}
    for v,lev,desc,s,e in idx:
        if v==var and lev==level:
            f=fhr_of(desc)
            if f in NEED and f not in sel: sel[f]=(s,e)
    return sel
def fetch_fields(url,sel):
    """sel {fhr:(s,e)} -> {fhr: 2D CONUS crop}; coalesce ranges"""
    items=sorted(sel.items(),key=lambda x:x[1][0])
    groups=[];cur=None
    for f,(s,e) in items:
        if cur and e is not None and cur[1] is not None and s==cur[1]+1 and (e-cur[0])<12e6: cur[1]=e; cur[2].append(f)
        else: cur=[s,e,[f]]; groups.append(cur)
    def one(g):
        data=get(url,(g[0],g[1] if g[1] is not None else ''))
        res={}; buf=io.BytesIO(data); 
        for f in g[2]:
            h=eccodes.codes_new_from_message(buf.read(_msglen(buf)))
            ni=eccodes.codes_get(h,'Ni'); nj=eccodes.codes_get(h,'Nj'); v=eccodes.codes_get_values(h).reshape(nj,ni); eccodes.codes_release(h)
            res[f]=crop(v); del v
        return res
    out={}
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(one,groups): out.update(r)
    return out
def _msglen(buf):
    p=buf.tell(); head=buf.read(16); buf.seek(p)
    return int.from_bytes(head[8:16],'big')
def crop(v):
    v=v.astype(np.float32)
    res=0.25 if v.shape[1]==1440 else 0.5; m=MK[res]
    return v[m['i0']:m['i0']+m['ni'],m['j0']:m['j0']+m['nj']].copy(),res
def smax(a,res):
    m=MK[res]; x=a.ravel()[m['ord']]; return np.maximum.reduceat(x,m['starts'])
def smean(a,res):
    m=MK[res]; x=a.ravel()[m['ord']]; return np.add.reduceat(x,m['starts'])/m['cnt']
def features(F):
    """F: dict name->{fhr:2D global field}. returns [15,48,NF]"""
    out=np.full((len(LEADS),48,NF),np.nan,np.float32)
    for li,L in enumerate(LEADS):
        st=steps(L)
        try:
            res=F['cape'][st[0]][1]
            g=lambda k,f: F[k][f][0] if F[k][f][1]==res else _regrid(F[k][f][0],res)
            cape=np.stack([g('cape',f) for f in st]); hl=np.stack([g('hlcy',f) for f in st]); gu=np.stack([g('gust',f) for f in st])
            ap=np.stack([g('apcp',f) for f in st]); t2=np.stack([g('t2',f) for f in st])
            pw=g('pwat',24*L); sw0=g('weasd',24*L-12) if (24*L-12) in F['weasd'] else g('weasd',st[0]); sw1=g('weasd',st[-1])
            u10,v10,u5,v5=(g(k,24*L) for k in ('u10','v10','u500','v500'))
        except KeyError as e:
            continue
        shear=np.hypot(u5-u10,v5-v10)
        cm=cape.max(0); hm=hl.max(0); cxh=(cape*np.clip(hl,0,None)).max(0)/1e4; gm=gu.max(0); at=ap.sum(0)
        cold=(ap*(t2<273.65)).sum(0); sg=np.clip(sw1-sw0,0,None)
        cols=[smax(cm,res),smean(cm,res),smax(hm,res),smean(hm,res),smax(cxh,res),smax(gm,res),smean(gm,res),smax(at,res),smean(at,res),smax(pw,res),
              smean(t2.mean(0),res)-273.15,smean(t2.min(0),res)-273.15,smax(sg,res),smean(sg,res),smax(shear,res),smean(shear,res),smax(cm*shear,res)/1e3,smean(cold,res),smax(cold,res)]
        out[li]=np.column_stack(cols)
    return out
def _regrid(a,res):  # 0.25 -> 0.5 by subsampling (only if mixed)
    return a[::2,::2] if res==0.5 else np.repeat(np.repeat(a,2,0),2,1)[:MK[0.25]['ni'],:MK[0.25]['nj']]
# ---------- sources
REF='https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast'
VARS={'cape':('cape_sfc','CAPE','surface'),'hlcy':('hlcy_hgt','HLCY','3000-0 m above ground'),'gust':('gust_sfc','GUST','surface'),'apcp':('apcp_sfc','APCP','surface'),
      't2':('tmp_2m','TMP','2 m above ground'),'pwat':('pwat_eatm','PWAT','entire atmosphere (considered as a single layer)'),'weasd':('weasd_sfc','WEASD','surface'),
      'u10':('ugrd_hgt','UGRD','10 m above ground'),'v10':('vgrd_hgt','VGRD','10 m above ground'),'u500':('ugrd_pres_abv700mb','UGRD','500 mb'),'v500':('vgrd_pres_abv700mb','VGRD','500 mb')}
def reforecast_cycle(date,mem='c00'):
    ymd=date.strftime('%Y%m%d')+'00'; F={}
    def job(args):
        k,folder=args; fn,var,lev=VARS[k]
        if folder=='Days:10-16': fn=fn.replace('_abv700mb','')
        url=f'{REF}/{date.year}/{ymd}/{mem}/{folder}/{fn}_{ymd}_{mem}.grib2'
        t=get(url+'.idx'); 
        if t is None: return k,{}
        return k,fetch_fields(url,pick(parse_idx(t.decode()),var,lev))
    with ThreadPoolExecutor(6) as ex:
        for k,d in ex.map(job,[(k,f) for k in VARS for f in ('Days:1-10','Days:10-16')]):
            F.setdefault(k,{}).update(d)
    return features(F)
LIVE='https://noaa-gefs-pds.s3.amazonaws.com'
LVARS={'cape':('s','CAPE','surface'),'hlcy':('s','HLCY','3000-0 m above ground'),'gust':('s','GUST','surface'),'apcp':('s','APCP','surface'),'t2':('s','TMP','2 m above ground'),
       'pwat':('s','PWAT','entire atmosphere (considered as a single layer)'),'weasd':('s','WEASD','surface'),'u10':('s','UGRD','10 m above ground'),'v10':('s','VGRD','10 m above ground'),
       'u500':('a','UGRD','500 mb'),'v500':('a','VGRD','500 mb')}
def live_cycle(date,mem='c00',cyc='00'):
    ymd=date.strftime('%Y%m%d'); F={k:{} for k in LVARS}
    need=sorted(set(NEED)|{24*L-12 for L in LEADS})
    def job(f):
        res={}
        if f<=240: bases=[f'{LIVE}/gefs.{ymd}/{cyc}/atmos/pgrb2sp25/ge{mem}.t{cyc}z.pgrb2s.0p25.f{f:03d}',f'{LIVE}/gefs.{ymd}/{cyc}/atmos/pgrb2ap5/ge{mem}.t{cyc}z.pgrb2a.0p50.f{f:03d}']
        else: bases=[f'{LIVE}/gefs.{ymd}/{cyc}/atmos/pgrb2ap5/ge{mem}.t{cyc}z.pgrb2a.0p50.f{f:03d}',f'{LIVE}/gefs.{ymd}/{cyc}/atmos/pgrb2bp5/ge{mem}.t{cyc}z.pgrb2b.0p50.f{f:03d}']
        for base in bases:
            t=get(base+'.idx')
            if t is None: continue
            idx=parse_idx(t.decode())
            for k,(kd,var,lev) in LVARS.items():
                if any(kk==k for kk,_ in res): continue
                for v,l,desc,s,e in idx:
                    if v==var and l==lev:
                        ok=(fhr_of(desc)==f) if var=='APCP' else desc.startswith(f'{f} hour fcst')
                        if ok:
                            d=get(base,(s,e if e is not None else '')); h=eccodes.codes_new_from_message(d)
                            res[(k,f)]=crop(eccodes.codes_get_values(h).reshape(eccodes.codes_get(h,'Nj'),eccodes.codes_get(h,'Ni'))); eccodes.codes_release(h); break
        return res
    with ThreadPoolExecutor(12) as ex:
        for r in ex.map(job,need):
            for (k,f),v in r.items(): F[k][f]=v
    return features(F)
