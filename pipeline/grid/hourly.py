# Hour-by-hour HRRR maps for the next 18 hours (newest complete hourly run) -> hourly.json
import sys, json, base64, datetime as dt, numpy as np, eccodes
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/home/claude/hrrr'); sys.path.insert(0,'/home/claude/grid'); sys.path.insert(0,'/home/claude/gefs')
import hrrrfeat as HR, gefsfeat as g, gridfeat as G
B='https://noaa-hrrr-bdp-pds.s3.amazonaws.com'
F={'refc':('REFC','entire atmosphere','inst','max'),'tmp':('TMP','2 m above ground','inst','mean'),'gust':('GUST','surface','inst','max'),
   'uh':('MXUPHL','5000-2000 m above ground','max','max'),'hail':('HAIL','surface','max','max'),
   'crain':('CRAIN','surface','inst','mean'),'csnow':('CSNOW','surface','inst','mean'),'cfrzr':('CFRZR','surface','inst','mean'),'cicep':('CICEP','surface','inst','mean')}
def latest():
    now=dt.datetime.now(dt.timezone.utc)
    for k in range(1,6):
        t=now-dt.timedelta(hours=k)
        if g.get(f'{B}/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf18.grib2.idx') is not None: return t.replace(minute=0,second=0,microsecond=0)
def one(t,f):
    url=f'{B}/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf{f:02d}.grib2'; idx=g.parse_idx(g.get(url+'.idx').decode()); out={}
    for k,(var,lev,kind,agg) in F.items():
        for v,l,desc,s,e in idx:
            if v==var and l==lev and ((kind=='max' and 'max' in desc) or (kind=='inst' and desc==f'{f} hour fcst')):
                h=eccodes.codes_new_from_message(g.get(url,(s,e if e is not None else '')))
                if HR.CM is None: HR.CM=HR.ensure_map(h)
                x=eccodes.codes_get_values(h); eccodes.codes_release(h)
                out[k]=HR.agg_max(x) if agg=='max' else HR.agg_mean(x); break
    return f,out
def enc(a): return base64.b64encode(np.clip(np.round(a),0,255).astype(np.uint8).tobytes()).decode()
if __name__=='__main__':
    t=latest(); hrs=list(range(1,19))
    with ThreadPoolExecutor(6) as ex: R=dict(ex.map(lambda f: one(t,f),hrs))
    L={'radar':[],'temp':[],'gust':[],'rot':[],'hail':[],'ptype':[]}
    for f in hrs:
        o=R[f]
        L['radar'].append(enc(np.maximum(o['refc'],0)))
        L['temp'].append(enc((o['tmp']-273.15)*9/5+32+60))
        L['gust'].append(enc(o['gust']*2.237))
        L['rot'].append(enc(o['uh']))
        L['hail'].append(enc(o['hail']*39.37*50))           # inches*50
        wet=o['refc']>=15
        pt=np.zeros(G.NC); pt[wet&(o['crain']>=0.3)]=1; pt[wet&(o['csnow']>=0.3)]=2; pt[wet&((o['cfrzr']>=0.3)|(o['cicep']>=0.3))]=3
        L['ptype'].append(enc(pt))
    times=[(t+dt.timedelta(hours=f)).strftime('%Y-%m-%dT%H:00Z') for f in hrs]
    import os
    if os.path.exists('/home/claude/grid/nhc.npz'):
        NH=np.load('/home/claude/grid/nhc.npz')
        if bool(NH['active']):
            W=[dt.datetime.fromisoformat(x) for x in NH['times']]
            for key,arr in (('nhc64','i64'),('nhc34','i34')):
                L[key]=[]
                for f in hrs:
                    tt=(t+dt.timedelta(hours=f)).replace(tzinfo=None); j=[i for i,w in enumerate(W) if w<=tt<w+dt.timedelta(hours=6)]
                    L[key].append(enc(NH[arr][j[0]]*100 if j else np.zeros(G.NC)))
    json.dump({'run':t.strftime('%Y-%m-%dT%H:00Z'),'times':times,'layers':L},open('/home/claude/grid/hourly.json','w'),separators=(',',':'))
    print('hourly run',t,'max radar',max(np.frombuffer(base64.b64decode(x),np.uint8).max() for x in L['radar']))
