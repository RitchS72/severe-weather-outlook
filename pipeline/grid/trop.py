# Hurricane tools: wind shear (the difference between the wind about 39,000 ft up, 200 mb, and about 5,000 ft up, 850 mb) and mid-level
# humidity (700-500 mb average, dry air), from the GEFS control run over 0-52 N, 150-15 W at 0.5 degrees: days 0-7 at 00Z and weeks 1-2.
# Writes trop/shear_<frame>.json and trop/dry_<frame>.json, loaded by the page only when shown.
import os, sys, json, base64, datetime as dt, numpy as np, requests, eccodes
GD='/home/claude/grid/'; OUT=GD+'trop'; os.makedirs(OUT,exist_ok=True); S=requests.Session(); GE='https://noaa-gefs-pds.s3.amazonaws.com'
LAT0,LON0,STEP=0.0,-150.0,0.5; LAT=LAT0+STEP*np.arange(105); LON=LON0+STEP*np.arange(271); RI=np.rint((90-LAT)/.5).astype(int); CI=np.rint((LON%360)/.5).astype(int)%720
WANT={('UGRD','200 mb'):'u2',('VGRD','200 mb'):'v2',('UGRD','850 mb'):'u8',('VGRD','850 mb'):'v8',('RH','700 mb'):'r7',('RH','600 mb'):'r6',('RH','500 mb'):'r5',('LAND','surface'):'land'}
def get(u,**k): r=S.get(u,timeout=120,**k); r.raise_for_status(); return r.content
def fields(run,f):
    out={}
    for sub in('a','b'):
        url=f'{GE}/gefs.{run:%Y%m%d}/00/atmos/pgrb2{sub}p5/gec00.t00z.pgrb2{sub}.0p50.f{f:03d}'
        try: idx=get(url+'.idx').decode().strip().split('\n')
        except Exception: continue
        for i,l in enumerate(idx):
            p=l.split(':'); k=WANT.get((p[3],p[4]))
            if k and k not in out:
                e=int(idx[i+1].split(':')[1])-1 if i+1<len(idx) else ''; h=eccodes.codes_new_from_message(get(url,headers={'Range':f'bytes={p[1]}-{e}'})); out[k]=eccodes.codes_get_values(h).reshape(361,720)[np.ix_(RI,CI)]; eccodes.codes_release(h)
    return out
def enc(v,land): return base64.b64encode(np.where(land,255,np.clip(np.round(v),0,254)).astype(np.uint8).tobytes()).decode()
def save(kind,key,v,land,label):
    json.dump({'key':key,'label':label,'src':'GEFS model (NOAA)','lat0':LAT0,'lon0':LON0,'step':STEP,'nr':len(LAT),'nc':len(LON),'a':enc(v,land)},open(f'{OUT}/{kind}_{key}.json','w'),separators=(',',':'))
if __name__=='__main__':
    P=np.load(GD+'pred_gefs.npz',allow_pickle=True); run=dt.date.fromisoformat(str(P['run'])); meta=f'{OUT}/index.json'
    if os.path.exists(meta) and json.load(open(meta)).get('run')==str(run) and not os.environ.get('FORCE_TROP'): print('hurricane tools already for',run); sys.exit()
    D={}
    for d in range(0,14):
        try: x=fields(run,24*d)
        except Exception as e: print('day',d,'skipped',repr(e)[:80]); continue
        if all(k in x for k in('u2','v2','u8','v8','r7','r5')): D[d]=x
    if not D: print('no GEFS fields'); sys.exit()
    land=None
    for x in D.values():
        if 'land' in x: land=x['land']>.5; break
    if land is None: land=np.zeros((len(LAT),len(LON)),bool)
    sh=lambda x:np.hypot(x['u2']-x['u8'],x['v2']-x['v8'])*1.94384; dry=lambda x:np.mean([x[k] for k in('r7','r6','r5') if k in x],0)
    frames=[]
    for d in range(0,8):
        if d in D: lab=f'{run+dt.timedelta(d):%a %b %-d}'; save('shear',f'day{d}',sh(D[d]),land,lab); save('dry',f'day{d}',dry(D[d]),land,lab); frames.append(f'day{d}')
    for k,(a,b) in {'wk1':(0,7),'wk2':(7,14)}.items():
        ds=[d for d in range(a,b) if d in D]
        if len(ds)>=4: lab=f'{run+dt.timedelta(a):%b %-d} – {run+dt.timedelta(b-1):%b %-d} average'; save('shear',k,np.mean([sh(D[d]) for d in ds],0),land,lab); save('dry',k,np.mean([dry(D[d]) for d in ds],0),land,lab); frames.append(k)
    json.dump({'run':str(run),'frames':frames},open(meta,'w')); print('hurricane tools',run,frames)
