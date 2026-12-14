# ECMWF ensemble (open data) -> per-cell features for lead days 1-8 (12Z-12Z windows), one member.
import sys; sys.path.insert(0,'/home/claude/grid'); sys.path.insert(0,'/home/claude/gefs')
import json, numpy as np, eccodes, datetime as dt, requests
from concurrent.futures import ThreadPoolExecutor
from scipy import ndimage
import gefsfeat as g, gridfeat as G
E='https://storage.googleapis.com/ecmwf-open-data'
MIRRORS=['https://storage.googleapis.com/ecmwf-open-data','https://data.ecmwf.int/forecasts']
S=requests.Session(); S.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=32,max_retries=3))
LEADS=range(1,9)
FE=['cape','cape_n','tp','tp_n','t2','t2min','td2','tcwv','shear','cxs','cxs_n','wind10','coldp','msl_min']
def steps(L): return [24*L-6,24*L,24*L+6,24*L+12]
NNI={}
def fetch(date,step,want,mem):
    r=None
    for sub in [m+'|ifs/0p25' for m in MIRRORS]+[E+'|0p4-beta']:
        mir,sub=sub.split('|'); base=f'{mir}/{date:%Y%m%d}/00z/{sub}/enfo/{date:%Y%m%d}000000-{step}h-enfo-ef'
        for _ in range(8):
            try: r=S.get(base+'.index',timeout=90)
            except Exception: r=None
            if r is not None and (r.status_code in (403,404) or (r.status_code==200 and r.text[:1]=='{')): break
            import time as _t; _t.sleep(10*(_+1))
        if r is not None and r.status_code==200 and r.text[:1]=='{': break
    if r is None or r.status_code!=200 or r.text[:1]!='{': return None
    out={}
    for l in r.text.splitlines():
        d=json.loads(l)
        num=d.get('number','0')
        if (mem==0 and d['type']=='cf') or (mem>0 and d['type']=='pf' and int(num)==mem):
            k=(d['param'],d.get('levelist',''))
            if k==('mucape',''): k=('cape','')
            if k in want and k not in out:
                b=b''
                for _ in range(6):
                    try: b=S.get(base+'.grib2',headers={'Range':f"bytes={d['_offset']}-{d['_offset']+d['_length']-1}"},timeout=90).content
                    except Exception: b=b''
                    if len(b)==d['_length'] and b[-4:]==b'7777': break
                    import time as _t; _t.sleep(5*(_+1))
                if not (len(b)==d['_length'] and b[-4:]==b'7777'): raise RuntimeError('incomplete download')
                h=eccodes.codes_new_from_message(b); ni=eccodes.codes_get(h,'Ni'); nj=eccodes.codes_get(h,'Nj')
                a=eccodes.codes_get_values(h).reshape(nj,ni); la0=eccodes.codes_get(h,'latitudeOfFirstGridPointInDegrees'); lo0=eccodes.codes_get(h,'longitudeOfFirstGridPointInDegrees')
                dl=eccodes.codes_get(h,'iDirectionIncrementInDegrees'); eccodes.codes_release(h)
                key=(ni,nj,la0,lo0)
                if key not in NNI:   # nearest source point for every 0.5-degree map point
                    rr=np.round((la0-(50-0.5*np.arange(G.M5.shape[0])))/dl).astype(int); cc=np.round((((-125+0.5*np.arange(G.M5.shape[1]))-lo0)%360)/dl).astype(int)%ni
                    NNI[key]=(rr,cc)
                rr,cc=NNI[key]; out[k]=a[np.ix_(rr,cc)].astype(np.float32)
    return out
def features(date,mem=0):
    want={('cape',''),('tp',''),('2t',''),('2d',''),('tcwv',''),('10u',''),('10v',''),('u','500'),('v','500'),('msl','')}
    allsteps=sorted({s for L in LEADS for s in steps(L)}|{24*L-12 for L in LEADS})
    with ThreadPoolExecutor(8) as ex: R=dict(zip(allsteps,ex.map(lambda s: fetch(date,s,want,mem),allsteps)))
    if any(R[s] is None for s in allsteps): return None
    need=('cape','')
    if any(need not in R[s] for s in allsteps): return None
    X=np.full((len(LEADS),G.NC,len(FE)),np.nan,np.float32); C=lambda a: a.ravel()[G.CELLS]
    nb=lambda a: ndimage.maximum_filter(a,3,mode='nearest')
    for li,L in enumerate(LEADS):
        st=steps(L); cape=np.stack([R[s][('cape','')] for s in st]).max(0)
        tp=np.clip(R[st[-1]][('tp','')]-R[24*L-12][('tp','')],0,None)*1000
        t2=np.stack([R[s][('2t','')] for s in st])-273.15
        o=R[24*L]; sh=np.hypot(o[('u','500')]-o[('10u','')],o[('v','500')]-o[('10v','')]); cxs=cape*sh/1e3
        w10=np.stack([np.hypot(R[s][('10u','')],R[s][('10v','')]) for s in st]).max(0)
        coldp=tp*(t2.mean(0)<0.5); msl=np.stack([R[s][('msl','')] for s in st]).min(0)/100
        X[li]=np.column_stack([C(cape),C(nb(cape)),C(tp),C(nb(tp)),C(t2.mean(0)),C(t2.min(0)),C(o[('2d','')]-273.15),C(o[('tcwv','')]),C(sh),C(cxs),C(nb(cxs)),C(w10),C(coldp),C(msl)])
    return X

def features_live(date):
    """newest run: control member if present, else member 1"""
    for mem in (0,1):
        try:
            X=features(date,mem)
            if X is not None: return X
        except Exception: pass
    return None
