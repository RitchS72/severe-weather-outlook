# Model soundings for the Hourly tab: the newest HRRR run's temperature, dew point, wind and height on 23 pressure levels plus the surface,
# averaged over each map square, for forecast hours 1, 3, 6, 9, 12, 15 and 18. Writes snd/fHH.json (loaded by the page only when a spot is clicked).
import sys, os, json, base64, datetime as dt, numpy as np, eccodes
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/home/claude/hrrr'); sys.path.insert(0,'/home/claude/grid'); sys.path.insert(0,'/home/claude/gefs')
import hrrrfeat as HR, gefsfeat as g, gridfeat as G
B='https://noaa-hrrr-bdp-pds.s3.amazonaws.com'; OUT='/home/claude/grid/snd'
LEV=[1000,975,950,925,900,875,850,825,800,775,750,725,700,650,600,550,500,450,400,350,300,250,200]
VARS=['TMP','DPT','UGRD','VGRD','HGT']; SFC={('PRES','surface'):'p',('HGT','surface'):'z',('TMP','2 m above ground'):'t',('DPT','2 m above ground'):'d',('UGRD','10 m above ground'):'u',('VGRD','10 m above ground'):'v'}
HOURS=[1,3,6,9,12,15,18]; ROT=None
def mean_cell(x):
    k=HR.CM>=0; return np.bincount(HR.CM[k],x[k],minlength=G.NC)/np.maximum(np.bincount(HR.CM[k],minlength=G.NC),1)
def one(t,f):
    global ROT
    url=f'{B}/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfprsf{f:02d}.grib2'; idx=g.parse_idx(g.get(url+'.idx').decode()); want={}
    for v,l,desc,s,e in idx:
        if desc!=f'{f} hour fcst': continue
        if v in VARS and l.endswith(' mb') and float(l.split()[0]) in LEV: want[(v,int(float(l.split()[0])))]=(s,e)
        elif (v,l) in SFC: want[SFC[(v,l)]]=(s,e)
    def get(item):
        k,(s,e)=item; h=eccodes.codes_new_from_message(g.get(url,(s,e if e is not None else '')))
        if HR.CM is None: HR.CM=HR.ensure_map(h)
        x=eccodes.codes_get_values(h)
        if k in('u','v') or (isinstance(k,tuple) and k[0] in('UGRD','VGRD')): lo=(eccodes.codes_get_array(h,'longitudes')+180)%360-180; a=np.sin(np.radians(38.5))*np.radians(lo+97.5); x=(x,np.cos(a),np.sin(a))
        eccodes.codes_release(h); return k,x
    with ThreadPoolExecutor(8) as ex: R=dict(ex.map(get,want.items()))
    def wind(ku,kv): (u,c,s),(v,_,_)=R[ku],R[kv]; return mean_cell(u*c+v*s)*1.94384, mean_cell(v*c-u*s)*1.94384      # knots, true north
    A=np.zeros((G.NC,len(LEV)+1,5),np.int16)      # level 0 = the surface; T and Td in 0.1 C, wind in knots, height in m above sea level (surface: pressure in 0.1 mb)
    A[:,0,0]=np.round((mean_cell(R['t'])-273.15)*10); A[:,0,1]=np.round((mean_cell(R['d'])-273.15)*10); u,v=wind('u','v'); A[:,0,2]=np.round(u); A[:,0,3]=np.round(v)
    A[:,0,4]=np.round(mean_cell(R['p'])/10)
    zs=mean_cell(R['z'])
    for j,p in enumerate(LEV,1):
        A[:,j,0]=np.round((mean_cell(R[('TMP',p)])-273.15)*10); A[:,j,1]=np.round((mean_cell(R[('DPT',p)])-273.15)*10)
        u,v=wind(('UGRD',p),('VGRD',p)); A[:,j,2]=np.round(np.clip(u,-300,300)); A[:,j,3]=np.round(np.clip(v,-300,300)); A[:,j,4]=np.round(mean_cell(R[('HGT',p)]))
    sf={}
    try:
        su=f'{B}/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf{f:02d}.grib2'; sidx=g.parse_idx(g.get(su+'.idx').decode())
        WANT={('REFC','entire atmosphere'):'refc',('MXUPHL','5000-2000 m above ground'):'uh',('CRAIN','surface'):'cr',('CSNOW','surface'):'cs',('CFRZR','surface'):'cf',('CICEP','surface'):'ci',('PWAT','entire atmosphere (considered as a single layer)'):'pw'}
        for v,l,desc,s0,e0 in sidx:
            k=WANT.get((v,l))
            if k and k not in sf and (('max' in desc) if k=='uh' else desc==f'{f} hour fcst'):
                h=eccodes.codes_new_from_message(g.get(su,(s0,e0 if e0 is not None else ''))); x=eccodes.codes_get_values(h); eccodes.codes_release(h)
                sf[k]=HR.agg_max(x) if k in('refc','uh') else mean_cell(x)
        wet=sf['refc']>=15; pt=np.zeros(G.NC); pt[wet&(sf['cr']>=.3)]=1; pt[wet&(sf['cs']>=.3)]=2; pt[wet&((sf['cf']>=.3)|(sf['ci']>=.3))]=3
        S4=np.stack([np.clip(np.maximum(sf['refc'],0),0,255),np.clip(sf['uh'],0,255),pt,np.clip(sf['pw']/25.4*50,0,255)],1).round().astype(np.uint8)      # per square: radar dBZ, storm rotation, precip type, precipitable water (1/50 in)
        sf=base64.b64encode(S4.tobytes()).decode()
    except Exception as x: print('surface fields skipped',f,repr(x)[:80]); sf=None
    return f,{'s':sf,'valid':(t+dt.timedelta(hours=f)).strftime('%Y-%m-%dT%H:00Z'),'zs':base64.b64encode(np.round(zs).astype(np.int16).tobytes()).decode(),'a':base64.b64encode(A.tobytes()).decode()}
def hourly_main():
    t=dt.datetime.fromisoformat(json.load(open('/home/claude/grid/hourly.json'))['run'].replace('Z','')); os.makedirs(OUT,exist_ok=True)
    meta=f'{OUT}/index.json'
    if os.path.exists(meta) and json.load(open(meta)).get('run')==f'{t:%Y-%m-%dT%H:00Z}' and not os.environ.get('FORCE_SND'): print('soundings already for',t); return
    hours=[int(a) for a in sys.argv[1:]] or HOURS; done=[]
    for f in hours:
        try: f,o=one(t,f); json.dump(dict(o,run=f'{t:%Y-%m-%dT%H:00Z}',lev=LEV),open(f'{OUT}/f{f:02d}.json','w'),separators=(',',':')); done.append(f)
        except Exception as e: print('sounding hour skipped',f,repr(e)[:100])
    json.dump({'run':f'{t:%Y-%m-%dT%H:00Z}','hours':done,'valid':[(t+dt.timedelta(hours=f)).strftime('%Y-%m-%dT%H:00Z') for f in done]},open(meta,'w')); print('soundings',t,'hours',done)

# ---------- Daily tab: one sounding per day at 00Z (6 pm Central), today and tomorrow from the HRRR 48-hour runs, days 2-7 from the GEFS control run ----------
GE='https://noaa-gefs-pds.s3.amazonaws.com'; GLEV=[1000,975,950,925,900,850,800,750,700,650,600,550,500,450,400,350,300,250,200]
def td_from_rh(tk,rh): tc=tk-273.15; a=np.log(np.clip(rh,1,100)/100)+17.625*tc/(243.04+tc); return 243.04*a/(17.625-a)
def hrrr_ext(valid):
    now=dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    for k in range(0,30):
        t=(now-dt.timedelta(hours=k)).replace(minute=0,second=0,microsecond=0)
        if t.hour%6: continue
        f=int((valid-t).total_seconds()//3600)
        if 0<f<=48 and g.get(f'{B}/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfprsf{f:02d}.grib2.idx') is not None: return t,f
def gefs_one(run,f):
    CL,CO=np.load('/home/claude/grid/cells.npy'); ix=np.rint((90-CL)/.5).astype(int)*720+np.rint((CO%360)/.5).astype(int); R={}
    for sub in('a','b'):
        url=f'{GE}/gefs.{run:%Y%m%d}/00/atmos/pgrb2{sub}p5/gec00.t00z.pgrb2{sub}.0p50.f{f:03d}'; idx=g.parse_idx(g.get(url+'.idx').decode())
        items=[]
        for v,l,desc,s,e in idx:
            if desc!=f'{f} hour fcst': continue
            if v in('TMP','RH','UGRD','VGRD','HGT') and l.endswith(' mb') and float(l.split()[0]) in GLEV: items.append(((v,int(float(l.split()[0]))),s,e))
            elif (v,l) in(('PRES','surface'),('HGT','surface'),('TMP','2 m above ground'),('RH','2 m above ground'),('UGRD','10 m above ground'),('VGRD','10 m above ground')): items.append(((v,l),s,e))
        def get(it):
            k,s,e=it; h=eccodes.codes_new_from_message(g.get(url,(s,e if e is not None else ''))); x=eccodes.codes_get_values(h)[ix]; eccodes.codes_release(h); return k,x
        with ThreadPoolExecutor(8) as ex: R.update(dict(ex.map(get,items)))
    A=np.zeros((G.NC,len(GLEV)+1,5),np.int16); kt=1.94384
    A[:,0,0]=np.round((R[('TMP','2 m above ground')]-273.15)*10); A[:,0,1]=np.round(td_from_rh(R[('TMP','2 m above ground')],R[('RH','2 m above ground')])*10)
    A[:,0,2]=np.round(R[('UGRD','10 m above ground')]*kt); A[:,0,3]=np.round(R[('VGRD','10 m above ground')]*kt); A[:,0,4]=np.round(R[('PRES','surface')]/10)
    for j,p in enumerate(GLEV,1):
        t=R.get(('TMP',p)); rh=R.get(('RH',p)); A[:,j,0]=np.round((t-273.15)*10); A[:,j,1]=np.round(td_from_rh(t,rh)*10) if rh is not None else -999
        A[:,j,2]=np.round(np.clip(R[('UGRD',p)]*kt,-300,300)); A[:,j,3]=np.round(np.clip(R[('VGRD',p)]*kt,-300,300)); A[:,j,4]=np.round(R[('HGT',p)])
    return A,R[('HGT','surface')]
def daily():
    import numpy as np
    P=np.load('/home/claude/grid/pred_gefs.npz',allow_pickle=True); run=dt.datetime.fromisoformat(str(P['run'])); meta=f'{OUT}/daily.json'
    old=json.load(open(meta)) if os.path.exists(meta) else {}; out={'gefs':str(run.date()),'days':[]}; hr_used=set()
    for i in range(8):
        valid=run+dt.timedelta(days=i+1); fn=f'{OUT}/d{i}.json'
        try:
            if i<2 and (h:=hrrr_ext(valid)):
                t,f=h; tag=f'HRRR {t:%Y-%m-%dT%H}Z'
                if old.get('days',[None]*8)[i:i+1]==[tag] and os.path.exists(fn): out['days'].append(tag); continue
                f,o=one(t,f); json.dump(dict(o,run=f'{t:%Y-%m-%dT%H:00Z}',lev=LEV,src='HRRR'),open(fn,'w'),separators=(',',':')); out['days'].append(tag); continue
            tag=f'GEFS {run:%Y-%m-%d}'
            if old.get('days',[None]*8)[i:i+1]==[tag] and os.path.exists(fn): out['days'].append(tag); continue
            A,zs=gefs_one(run,24*(i+1))
            json.dump({'valid':valid.strftime('%Y-%m-%dT%H:00Z'),'run':f'{run:%Y-%m-%d}T00:00Z','lev':GLEV,'src':'GEFS','zs':base64.b64encode(np.round(zs).astype(np.int16).tobytes()).decode(),'a':base64.b64encode(A.tobytes()).decode()},open(fn,'w'),separators=(',',':')); out['days'].append(tag)
        except Exception as e: print('daily sounding skipped',i,repr(e)[:120]); out['days'].append(None)
    json.dump(out,open(meta,'w')); print('daily soundings',out)

# ---------- Tomorrow, every hour (6 am to 5 am Central) from the newest HRRR 48-hour run: where to be the next day ----------
def tomorrow():
    P=np.load('/home/claude/grid/pred_gefs.npz',allow_pickle=True); d0=dt.datetime.fromisoformat(str(P['run'])); v0=d0+dt.timedelta(days=1,hours=12)
    valid=[v0+dt.timedelta(hours=h) for h in range(24)]
    h=hrrr_ext(valid[-1]) or next((x for v in valid[::-1] if (x:=hrrr_ext(v))),None)      # the newest run; hours past its 48 hours are left out until the next run
    if not h: print('no HRRR run reaches tomorrow yet'); return
    t,_=h; meta=f'{OUT}/tomorrow.json'; tag=f'{t:%Y-%m-%dT%H}Z {v0:%Y-%m-%d} s'      # ' s': files carry the surface fields
    if os.path.exists(meta) and json.load(open(meta)).get('tag')==tag: print('tomorrow soundings already from',tag); return
    done=[]
    for j,v in enumerate(valid):
        f=int((v-t).total_seconds()//3600)
        if not 0<f<=48: done.append(None); continue
        try: _,o=one(t,f); json.dump(dict(o,run=f'{t:%Y-%m-%dT%H:00Z}',lev=LEV,src='HRRR'),open(f'{OUT}/t{j:02d}.json','w'),separators=(',',':')); done.append(v.strftime('%Y-%m-%dT%H:00Z'))
        except Exception as e: print('tomorrow sounding skipped',v,repr(e)[:100]); done.append(None)
    json.dump({'tag':tag,'run':f'{t:%Y-%m-%dT%H:00Z}','day':f'{v0:%Y-%m-%d}','valid':done},open(meta,'w')); print('tomorrow soundings',tag,sum(x is not None for x in done),'hours')

if __name__=='__main__':
    if sys.argv[1:2]==['tomorrow']: tomorrow()
    elif sys.argv[1:2]==['daily']: daily()
    else: hourly_main()
