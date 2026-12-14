# HRRR 06Z run -> per-cell features for day 1 (12Z-12Z, f07-f30) and day 2 (f31-f48).
import sys; sys.path.insert(0,'/home/claude/grid'); sys.path.insert(0,'/home/claude/gefs')
import numpy as np, eccodes, os, datetime as dt
from scipy import ndimage
from concurrent.futures import ThreadPoolExecutor
import gefsfeat as g, gridfeat as G
BASE='https://noaa-hrrr-bdp-pds.s3.amazonaws.com'
MAPF='/home/claude/hrrr/hrrr_cellmap16.npy'
FIELDS={'uh':('MXUPHL','5000-2000 m above ground','max'),'hail':('HAIL','surface','max'),'wind':('WIND','10 m above ground','max'),
        'frz':('CFRZR','surface','inst'),'snw':('CSNOW','surface','inst'),'ap':('APCP','surface','acc1'),'refc':('REFC','entire atmosphere','inst')}
HOURLY={'uh','hail','wind'}; DAYS={1:range(7,31),2:range(31,49)}
# windows (valid days, 12Z-12Z) per run hour: day offset from the run date -> (hours, model lead)
# model lead 1 = 24-h window, lead 2 = 18-h window (as trained on 06Z runs)
WINDOWS={'06':{0:(range(7,31),1),1:(range(31,49),2)},
         '12':{0:(range(1,25),1),1:(range(25,43),2)},
         '18':{1:(range(19,43),1)},
         '00':{0:(range(13,37),1)}}
FEAT=['uh','uh_n','uh75','hail','hail_n','wind','wind_n','frzp','snowp','refc','apcp']
def cellmap(lat,lon):
    r=np.round((50-lat)/0.5).astype(int); c=np.round(((lon+180)%360-180+125)/0.5).astype(int)
    ok=(r>=0)&(r<G.M5.shape[0])&(c>=0)&(c<G.M5.shape[1]); idx=-np.ones(G.M5.size,int); idx[G.CELLS]=np.arange(G.NC)
    m=np.full(lat.shape,-1,int); m[ok]=idx[r[ok]*G.M5.shape[1]+c[ok]]; return m
def ensure_map(h):
    if not os.path.exists(MAPF):
        raise SystemExit('missing HRRR cell map')
        la,lo=eccodes.codes_get_array(h,'latitudes'),eccodes.codes_get_array(h,'longitudes'); np.save(MAPF,cellmap(la,lo))
    return np.load(MAPF).astype(np.int64)
CM=None; ORD=None
def agg_max(v):
    o=np.full(G.NC,-np.inf); np.maximum.at(o,CM[CM>=0],v[CM>=0]); return o
def agg_mean(v):
    k=CM>=0; return np.bincount(CM[k],v[k],minlength=G.NC)/np.maximum(np.bincount(CM[k],minlength=G.NC),1)
def to2d(v):
    a=np.full(G.M5.size,np.nan); a[G.CELLS]=v; return a.reshape(G.M5.shape)
def nb(v): a=np.nan_to_num(to2d(v),nan=-1e9); return ndimage.maximum_filter(a,3,mode='nearest').ravel()[G.CELLS]
def run_features(date,cyc='06',windows=None):
    global CM
    ymd=date.strftime('%Y%m%d'); W=windows or {k-1:(v,k) for k,v in DAYS.items()}
    hours=sorted({f for rg,_ in W.values() for f in rg})
    def job(f):
        url=f'{BASE}/hrrr.{ymd}/conus/hrrr.t{cyc}z.wrfsfcf{f:02d}.grib2'
        t=g.get(url+'.idx')
        if t is None: return f,None
        idx=g.parse_idx(t.decode()); res={}
        for k,(var,lev,kind) in FIELDS.items():
            if k not in HOURLY and f%3!=0: continue
            for v,l,desc,s,e in idx:
                if v==var and l==lev and ((kind=='max' and 'max' in desc) or (kind=='inst' and desc==f'{f} hour fcst') or (kind=='acc1' and desc==f'{f-1}-{f} hour acc fcst')):
                    if kind=='acc1' and f%3==0:   # 3-hour total: use the 0-f acc difference? simpler: 1-h acc x3
                        pass
                    res[k]=(s,e); break
        out={}
        for k,(s,e) in res.items():
            h=eccodes.codes_new_from_message(g.get(url,(s,e if e is not None else '')))
            global CM
            if CM is None: CM=ensure_map(h)
            v=eccodes.codes_get_values(h); eccodes.codes_release(h)
            if k in ('uh','hail','wind','refc'): out[k]=agg_max(v)
            elif k=='ap': out[k]=agg_mean(v)
            else: out[k]=agg_mean(v)
        return f,out
    H={}
    with ThreadPoolExecutor(8) as ex:
        for f,o in ex.map(job,hours):
            if o is None: return None
            H[f]=o
    X=np.full((2,G.NC,len(FEAT)),np.nan,np.float32); OUT={}
    for doff,(rg,mlead) in W.items():
        d=doff+1
        hs=[f for f in rg if f in H]
        uh=np.max([H[f]['uh'] for f in hs],0); hail=np.max([H[f]['hail'] for f in hs],0)*39.37; wind=np.max([H[f]['wind'] for f in hs],0)
        uh75=np.sum([H[f]['uh']>75 for f in hs],0)
        h3=[f for f in hs if f%3==0]
        frzp=np.sum([H[f]['frz']*H[f]['ap']*3 for f in h3],0); snowp=np.sum([H[f]['snw']*H[f]['ap']*3 for f in h3],0)
        refc=np.max([H[f]['refc'] for f in h3],0); ap=np.sum([H[f]['ap']*3 for f in h3],0)
        row=np.column_stack([uh,nb(uh),uh75,hail,nb(hail),wind,nb(wind),frzp,snowp,refc,ap]).astype(np.float32)
        if windows is None: X[d-1]=row
        else: OUT[doff]=(row,mlead)
    return X if windows is None else OUT
