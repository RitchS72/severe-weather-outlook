# Dew point tool: each storm day's high dew point (12Z to 12Z) for 35 days from the GEFS control run's 2 m moisture, the same
# ingredient (q2_max) the app's day-ahead and week-2 models use, turned into dew point with each square's usual surface pressure.
# Also the usual (2000-2019 GEFS reforecast, td_clim.npz) for those days and for the next 13 months. Writes dew/dew.json.
import os, sys, json, base64, datetime as dt, numpy as np, requests, eccodes
from concurrent.futures import ThreadPoolExecutor
GD='/home/claude/grid/'; OUT=GD+'dew'; os.makedirs(OUT,exist_ok=True); S=requests.Session(); GE='https://noaa-gefs-pds.s3.amazonaws.com'
CL,CO=np.load(GD+'cells.npy') if os.path.exists(GD+'cells.npy') else np.load(os.path.dirname(os.path.abspath(__file__))+'/cells.npy')
RI=np.clip(np.rint((90-CL)/.5).astype(int),0,360); CI=np.rint((CO%360)/.5).astype(int)%720
def get(u,**k): r=S.get(u,timeout=120,**k); r.raise_for_status(); return r.content
def q2(run,f):
    url=f'{GE}/gefs.{run:%Y%m%d}/00/atmos/pgrb2bp5/gec00.t00z.pgrb2b.0p50.f{f:03d}'
    idx=get(url+'.idx').decode().strip().split('\n')
    for i,l in enumerate(idx):
        p=l.split(':')
        if p[3]=='SPFH' and p[4]=='2 m above ground':
            e=int(idx[i+1].split(':')[1])-1 if i+1<len(idx) else ''; h=eccodes.codes_new_from_message(get(url,headers={'Range':f'bytes={p[1]}-{e}'})); v=eccodes.codes_get_values(h).reshape(361,720); eccodes.codes_release(h); return f,v[RI,CI]
    raise KeyError
def td_f(q,p):      # 2 m specific humidity (kg/kg) and pressure (mb) -> dew point, F
    e=np.maximum(q*p/(0.622+0.378*q),1e-3); l=np.log(e/6.112); return (243.5*l/(17.67-l))*1.8+32
enc=lambda a:base64.b64encode(np.where(np.isfinite(a),np.clip(np.round(a+40),0,254),255).astype(np.uint8).tobytes()).decode()
if __name__=='__main__':
    P=np.load(GD+'pred_gefs.npz',allow_pickle=True); run=dt.date.fromisoformat(str(P['run'])); meta=OUT+'/dew.json'
    old=json.load(open(meta)) if os.path.exists(meta) else {}
    # the newest 00Z run, back up to 2 days, preferring one that reaches 35 days
    cand=[run-dt.timedelta(k) for k in range(3)]; use=None
    for r in cand:
        try: get(f'{GE}/gefs.{r:%Y%m%d}/00/atmos/pgrb2bp5/gec00.t00z.pgrb2b.0p50.f840.idx'); use=r; break
        except Exception: continue
    use=use or run
    if old.get('run')==str(use) and not os.environ.get('FORCE_DEW'): print('dew points already for',use); sys.exit()
    o=json.load(open(GD+'snd/f06.json')) if os.path.exists(GD+'snd/f06.json') else None
    zs=np.frombuffer(base64.b64decode(o['zs']),np.int16).astype(float) if o else np.zeros(len(CL))
    pres=1013.25*(1-2.25577e-5*np.clip(zs,0,None))**5.25588
    steps=list(range(12,241,3))+list(range(246,841,6))
    def safe(f):
        try: return q2(use,f)
        except Exception: return f,None
    with ThreadPoolExecutor(10) as ex: Q=dict(ex.map(safe,steps))
    days=[]; dates=[]
    for d in range(35):      # storm day d: 12Z on run+d to 12Z the next day
        fs=[f for f in steps if 24*d+12<=f<24*d+36 and Q.get(f) is not None]
        if len(fs)<3: break
        days.append(td_f(np.max([Q[f] for f in fs],0),pres)); dates.append(str(use+dt.timedelta(d)))
    if not days: print('no GEFS moisture'); sys.exit()
    C=np.load(GD+'td_clim.npz')['td']/2.0
    yd=lambda d:min(dt.date.fromisoformat(d).timetuple().tm_yday,365)-1
    usual=[C[yd(d)] for d in dates]
    mon=[]; y,m=use.year,use.month
    for k in range(13):
        a=dt.date(y+(m-1+k)//12,(m-1+k)%12+1,1); b=dt.date(a.year+(a.month)//12,a.month%12+1,1)
        mon.append([f'{a:%Y-%m}',enc(np.mean([C[min(x.timetuple().tm_yday,365)-1] for x in (a+dt.timedelta(i) for i in range((b-a).days))],0))])
    json.dump({'run':str(use),'src':'GEFS (NOAA)','dates':dates,'day':[enc(x) for x in days],'usual':[enc(x) for x in usual],'month_usual':mon},open(meta,'w'),separators=(',',':'))
    print('dew points',use,len(days),'days')
