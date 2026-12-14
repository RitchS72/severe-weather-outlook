# GEFS -> 0.5-degree grid features over the lower 48 (land cells), per lead day 1-15.
import sys; sys.path.insert(0,'/home/claude/gefs')
import numpy as np, eccodes
from scipy import ndimage
from concurrent.futures import ThreadPoolExecutor
import gefsfeat as g
M5=g.MK[0.5]['M']; CELLS=np.flatnonzero(M5.ravel()>=0); NC=len(CELLS)
LAT=50-0.5*np.arange(M5.shape[0]); LON=-125+0.5*np.arange(M5.shape[1])
LEADS=list(range(1,16))
def need(k):
    s=set()
    for L in LEADS:
        if k in ('cape','hlcy','gust','apcp','t2'): s|={24*L-6,24*L,24*L+6,24*L+12}
        elif k=='weasd': s|={24*L-12,24*L+12}
        elif k=='tmax': s|={24*L-6,24*L}
        elif k=='tmin': s|={max(6,24*L-18),max(12,24*L-12)}
        else: s|={24*L}
    return s
FEAT=['cape','hlcy','cxh','gust','apcp','pwat','t2','t2min','snow','shear','cxs','coldp','tmax','tmin','n_cape','n_cxh','n_cxs','n_gust','n_apcp','n_snow']
NF=len(FEAT)
def to05(a,res,how):
    if res==0.5: return a
    if how=='max': a=ndimage.maximum_filter(a,3,mode='nearest')
    elif how=='min': a=ndimage.minimum_filter(a,3,mode='nearest')
    return a[::2,::2][:M5.shape[0],:M5.shape[1]]
HOW={'cape':'max','hlcy':'max','gust':'max','apcp':'mean','t2':'mean','weasd':'mean','pwat':'mean','u10':'mean','v10':'mean','u500':'mean','v500':'mean','tmax':'max','tmin':'min'}
def features(F):
    out=np.full((len(LEADS),NC,NF),np.nan,np.float16)
    G=lambda k,f: to05(*F[k][f],HOW[k])
    for li,L in enumerate(LEADS):
        st=[24*L-6,24*L,24*L+6,24*L+12]
        try:
            cape=np.stack([G('cape',f) for f in st]); hl=np.stack([G('hlcy',f) for f in st]); gu=np.stack([G('gust',f) for f in st])
            ap=np.stack([G('apcp',f) for f in st]); t2=np.stack([G('t2',f) for f in st])
            pw=G('pwat',24*L); sw0=G('weasd',24*L-12) if (24*L-12) in F['weasd'] else G('weasd',st[0]); sw1=G('weasd',st[-1])
            u10,v10,u5,v5=(G(k,24*L) for k in ('u10','v10','u500','v500'))
            tx=np.maximum(G('tmax',24*L-6),G('tmax',24*L)); tn=np.minimum(G('tmin',max(6,24*L-18)),G('tmin',max(12,24*L-12)))
        except KeyError: continue
        sh=np.hypot(u5-u10,v5-v10); cm=cape.max(0); cxh=(cape*np.clip(hl,0,None)).max(0)/1e4; gm=gu.max(0); at=ap.sum(0)
        cold=(ap*(t2<273.65)).sum(0); sg=np.clip(sw1-sw0,0,None); cxs=cm*sh/1e3
        nb=lambda a: ndimage.maximum_filter(a,3,mode='nearest')
        L2=[cm,hl.max(0),cxh,gm,at,pw,t2.mean(0)-273.15,t2.min(0)-273.15,sg,sh,cxs,cold,tx-273.15,tn-273.15,nb(cm),nb(cxh),nb(cxs),nb(gm),nb(at),nb(sg)]
        out[li]=np.stack([a.ravel()[CELLS] for a in L2],1).astype(np.float16)
    return out
VARS=dict(g.VARS); VARS['tmax']=('tmax_2m','TMAX','2 m above ground'); VARS['tmin']=('tmin_2m','TMIN','2 m above ground')
def pick(idx,var,lev,nd):
    sel={}
    for v,l,desc,s,e in idx:
        if v==var and l==lev:
            f=g.fhr_of(desc) if var in ('APCP','TMAX','TMIN') else g.fhr_of(desc)
            if f in nd and f not in sel: sel[f]=(s,e)
    return sel
def reforecast_cycle(date,mem='c00'):
    ymd=date.strftime('%Y%m%d')+'00'; F={}
    def job(a):
        k,folder=a; fn,var,lev=VARS[k]
        if folder=='Days:10-16': fn=fn.replace('_abv700mb','')
        url=f'{g.REF}/{date.year}/{ymd}/{mem}/{folder}/{fn}_{ymd}_{mem}.grib2'
        t=g.get(url+'.idx')
        if t is None: return k,{}
        return k,g.fetch_fields(url,pick(g.parse_idx(t.decode()),var,lev,need(k)))
    with ThreadPoolExecutor(6) as ex:
        for k,d in ex.map(job,[(k,f) for k in VARS for f in ('Days:1-10','Days:10-16')]): F.setdefault(k,{}).update(d)
    return features(F)
LV=dict(g.LVARS); LV['tmax']=('s','TMAX','2 m above ground'); LV['tmin']=('s','TMIN','2 m above ground')
def live_cycle(date,mem='c00',cyc='00'):
    ymd=date.strftime('%Y%m%d'); F={k:{} for k in LV}
    allf=sorted(set().union(*[need(k) for k in LV]))
    def job(f):
        res={}
        if f<=240: bases=[f'{g.LIVE}/gefs.{ymd}/{cyc}/atmos/pgrb2sp25/ge{mem}.t{cyc}z.pgrb2s.0p25.f{f:03d}',f'{g.LIVE}/gefs.{ymd}/{cyc}/atmos/pgrb2ap5/ge{mem}.t{cyc}z.pgrb2a.0p50.f{f:03d}']
        else: bases=[f'{g.LIVE}/gefs.{ymd}/{cyc}/atmos/pgrb2ap5/ge{mem}.t{cyc}z.pgrb2a.0p50.f{f:03d}',f'{g.LIVE}/gefs.{ymd}/{cyc}/atmos/pgrb2bp5/ge{mem}.t{cyc}z.pgrb2b.0p50.f{f:03d}']
        for base in bases:
            t=g.get(base+'.idx')
            if t is None: continue
            idx=g.parse_idx(t.decode())
            for k,(kd,var,lev) in LV.items():
                if f not in need(k) or (k,f) in res: continue
                for v,l,desc,s,e in idx:
                    if v==var and l==lev:
                        ok=(g.fhr_of(desc)==f) if var in ('APCP','TMAX','TMIN') else desc.startswith(f'{f} hour fcst')
                        if ok:
                            h=eccodes.codes_new_from_message(g.get(base,(s,e if e is not None else '')))
                            res[(k,f)]=g.crop(eccodes.codes_get_values(h).reshape(eccodes.codes_get(h,'Nj'),eccodes.codes_get(h,'Ni'))); eccodes.codes_release(h); break
        return res
    with ThreadPoolExecutor(12) as ex:
        for r in ex.map(job,allf):
            for (k,f),v in r.items(): F[k][f]=v
    return features(F)
