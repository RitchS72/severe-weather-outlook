# Hour-by-hour HRRR maps for the next 18 hours (newest complete hourly run) -> hourly.json
import sys, json, base64, datetime as dt, numpy as np, eccodes
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/home/claude/hrrr'); sys.path.insert(0,'/home/claude/grid'); sys.path.insert(0,'/home/claude/gefs')
import hrrrfeat as HR, gefsfeat as g, gridfeat as G
B='https://noaa-hrrr-bdp-pds.s3.amazonaws.com'
F={'refc':('REFC','entire atmosphere','inst','max'),'tmp':('TMP','2 m above ground','inst','mean'),'dpt':('DPT','2 m above ground','inst','mean'),'gust':('GUST','surface','inst','max'),
   'uh':('MXUPHL','5000-2000 m above ground','max','max'),'hail':('HAIL','surface','max','max'),
   'crain':('CRAIN','surface','inst','mean'),'csnow':('CSNOW','surface','inst','mean'),'cfrzr':('CFRZR','surface','inst','mean'),'cicep':('CICEP','surface','inst','mean'),
   'pwat':('PWAT','entire atmosphere (considered as a single layer)','inst','mean')}
# surface pressure and jet-stream wind (about 34,000 ft) on a 1-degree grid that also covers the nearby ocean, for the simulated radar view
W={'mslp':('MSLMA','mean sea level'),'ju':('UGRD','250 mb'),'jv':('VGRD','250 mb')}
WLA,WLO=51-np.arange(30),-130+np.arange(69); WB=None
def wide_setup(h):
    global WB
    la,lo=eccodes.codes_get_array(h,'latitudes'),(eccodes.codes_get_array(h,'longitudes')+180)%360-180
    r,c=np.round(51-la).astype(int),np.round(lo+130).astype(int); ok=(r>=0)&(r<len(WLA))&(c>=0)&(c<len(WLO))
    a=np.sin(np.radians(38.5))*np.radians(lo+97.5)                    # HRRR winds follow its own map grid; turn them to true north
    WB=(np.where(ok,r*len(WLO)+c,-1),np.cos(a),np.sin(a))
def wide(x):
    k=WB[0]>=0; n=np.bincount(WB[0][k],minlength=len(WLA)*len(WLO)); m=np.bincount(WB[0][k],x[k],minlength=n.size)/np.maximum(n,1); return np.where(n>=200,m,np.nan)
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
    try:
        raw={}
        for k,(var,lev) in W.items():
            for v,l,desc,s,e in idx:
                if v==var and l==lev and desc==f'{f} hour fcst':
                    h=eccodes.codes_new_from_message(g.get(url,(s,e if e is not None else '')))
                    if WB is None: wide_setup(h)
                    raw[k]=eccodes.codes_get_values(h); eccodes.codes_release(h); break
        if len(raw)==3: out['wide']=(wide(raw['mslp'])/100,wide(raw['ju']*WB[1]+raw['jv']*WB[2])*1.94384,wide(raw['jv']*WB[1]-raw['ju']*WB[2])*1.94384)
    except Exception as x: print('pressure/jet skipped',f,repr(x)[:80])
    return f,out
def enc(a): return base64.b64encode(np.clip(np.round(a),0,255).astype(np.uint8).tobytes()).decode()
if __name__=='__main__':
    t=latest(); hrs=list(range(1,19))
    with ThreadPoolExecutor(6) as ex: R=dict(ex.map(lambda f: one(t,f),hrs))
    L={'radar':[],'temp':[],'gust':[],'rot':[],'hail':[],'ptype':[],'pwat':[],'dew':[]}
    for f in hrs:
        o=R[f]
        L['radar'].append(enc(np.maximum(o['refc'],0)))
        L['temp'].append(enc((o['tmp']-273.15)*9/5+32+60))
        L['dew'].append(enc((o['dpt']-273.15)*9/5+32+40) if 'dpt' in o else '')      # dew point, F+40
        L['gust'].append(enc(o['gust']*2.237))
        L['rot'].append(enc(o['uh']))
        L['hail'].append(enc(o['hail']*39.37*50))           # inches*50
        wet=o['refc']>=15
        pt=np.zeros(G.NC); pt[wet&(o['crain']>=0.3)]=1; pt[wet&(o['csnow']>=0.3)]=2; pt[wet&((o['cfrzr']>=0.3)|(o['cicep']>=0.3))]=3
        L['ptype'].append(enc(pt)); L['pwat'].append(enc(o.get('pwat',np.zeros(G.NC))/25.4*50))      # precipitable water, 1/50 inch (up to 5.1 in)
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
    WIDE=None
    if all('wide' in R[f] for f in hrs):      # 255 = no data; pressure = 950 + x/2 hPa; wind parts = (x-127)*2 knots
        b=lambda a: base64.b64encode(np.where(np.isfinite(a),np.clip(np.round(np.nan_to_num(a)),0,254),255).astype(np.uint8).tobytes()).decode()
        WIDE={'lat0':51,'lon0':-130,'nr':len(WLA),'nc':len(WLO),'p':[b((R[f]['wide'][0]-950)*2) for f in hrs],'u':[b(R[f]['wide'][1]/2+127) for f in hrs],'v':[b(R[f]['wide'][2]/2+127) for f in hrs]}
    pwn={}
    try:      # usual precipitable water for today and the next 2 days (1991-2020, NOAA PSL), 1/50 inch
        PC=np.load('/home/claude/grid/pw_clim.npz')['pw']
        for k in range(3):
            d=(t+dt.timedelta(days=k)).date(); pwn[str(d)]=enc(PC[min(d.timetuple().tm_yday,365)-1]/2/25.4*50)
    except Exception as e: print('usual moisture skipped',e)
    json.dump({'pwn':pwn,'wide':WIDE,'run':t.strftime('%Y-%m-%dT%H:00Z'),'times':times,'layers':L},open('/home/claude/grid/hourly.json','w'),separators=(',',':'))
    print('hourly run',t,'max radar',max(np.frombuffer(base64.b64decode(x),np.uint8).max() for x in L['radar']))
