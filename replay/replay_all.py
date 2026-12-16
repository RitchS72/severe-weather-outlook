# Replays past mornings with the live map's own forecast code, using only what was out by about 12:50 UTC that day.
# usage: replay.py <first day> <last day> <output folder>      (one extra warm-up day is run first and not saved)
# Never touches the live map. Days 1-3 only: that is all the learning step uses.
import sys, os, json, time, traceback, datetime as dt, numpy as np
for d in ('ecmwf','hurr','hrrr','gefs','grid'): sys.path.insert(0,f'/home/claude/{d}')
first,last=(dt.date.fromisoformat(x) for x in sys.argv[1:3]); OUT=sys.argv[3]; os.makedirs(OUT,exist_ok=True)
os.environ['STATE_DIR']='/home/claude/empty_state'; os.makedirs('/home/claude/empty_state',exist_ok=True)   # no learned corrections in the replay
import requests, gridfeat as G, ecfeat as ECF, spc_live, track
GD='/home/claude/grid/'
for f in ('hrrr_hist.pkl','pred.npz','pred_gefs.npz','score_log.json','learned.json','cand.pkl'):
    if os.path.exists(GD+f): os.remove(GD+f)
G.LEADS=[1,2,3]
def once(s,a,b): assert s.count(a)==1,a; return s.replace(a,b)

# GEFS step: the live script, cut off before the parts the replay does not need
gs=open(GD+'predict_gefs.py').read(); cut='# hurricane / tropical storm week 1'; assert gs.count(cut)==1; gs=gs.split(cut)[0]
gs=once(gs,"BANDS={'d1-3':range(1,4),'d4-8':range(4,9)}","BANDS={'d1-3':range(1,4)}")
gs=once(gs,"for i in range(15)]; DOY","for i in range(15)]; DOY")
gs=once(gs,"A5=XL[:5]","ENS={}; A5=XL[:5]")
gs=once(gs,"if not 3<=Le<=8: continue","if not 3<=Le<=8 or L!=3: continue")
gs=once(gs,"for L in XM['days'][n]:","for L in [q for q in XM['days'][n] if q<=3]:")
gs+="\nnp.savez('/home/claude/grid/pred_gefs.npz',ec=str(ECDATE or ''),day=DAY,wk1=WK1,tmax=np.zeros(1),tmin=np.zeros(1),gate=np.array(gate,dtype=object),run=str(run),xl0=XL[0,:3].astype(np.float32))\n"
# HRRR + SPC step: the live script; also keep the odds from before SPC is mixed in, so the two can be compared
hs=open(GD+'predict_hrrr.py').read()
hs=once(hs,"# blend with SPC's current outlook","OWNDAY=DAY.copy()\n# blend with SPC's current outlook")
hs=once(hs,"raw=RAWDAY[:,:8]","own=OWNDAY[:,:8],raw=RAWDAY[:,:8]")

D=None; EC={}
def ec_live(date):
    # the 00 UTC European run is not out yet when the live map picks up the new GEFS run, so only older runs are allowed
    if date>=D: return None
    Le=(D+dt.timedelta(2)-date).days+1
    if not 3<=Le<=8: return None
    ECF.LEADS=[Le]; X=np.full((8,G.NC,len(ECF.FE)),np.nan,np.float32)
    for mem in (0,1):
        try:
            x=ECF.features(date,mem)
            if x is not None: X[Le-1]=x[0]; return X
        except Exception: pass
    return None
ECF.features_live=ec_live
real_get=requests.get; SPC={}
def spc_archive(day=1):
    if (D,day) in SPC: return SPC[(D,day)]
    for t in (('1300','1200') if day==1 else ('0700','0600')):
        u=f'https://www.spc.noaa.gov/products/outlook/archive/{D.year}/day{day}otlk_{D:%Y%m%d}_{t}-shp.zip'
        spc_live.requests=type('R',(),{'get':staticmethod(lambda *_a,u=u,**k: real_get(u,timeout=60))})
        for k in range(3):
            try: o=real_day1(day); break
            except Exception as e: o=None; print('spc retry',D,day,t,e); time.sleep(5)
        if o and o.get('valid')==D+dt.timedelta(day-1): SPC[(D,day)]=o; return o
    print('SPC outlook missing',D,day); SPC[(D,day)]=None; return None
real_day1=spc_live.day1; spc_live.day1=spc_archive

def script(src,*args):
    old=sys.argv; sys.argv=['x',*args]
    try: exec(compile(src,'live','exec'),{'__name__':'live'})
    finally: sys.argv=old
HZ=['torn','torn_ef2plus','hail','hail_2in','wind']
LA,LO=track.cells(); bad=0
for j in range((last-first).days+2):
    D=first+dt.timedelta(j-1); t0=time.time()
    try:
        script(gs,str(D)); t1=time.time()
        script(hs,str(D),'06')                          # the newest 2-day HRRR run at that hour
        P=np.load(GD+'pred.npz',allow_pickle=True); gate=P['gate'].item(); spc=P['spcraw'].item()
        if D>=first:
            if 1 not in gate['wind'].get('hrrr',[]): raise RuntimeError('no HRRR')
            X={}
            for n in track.HAZ:
                h=HZ.index(n)
                for k in range(3):
                    X[f'raw_{n}_{k}']=track.enc(P['raw'][h,k]); X[f'own_{n}_{k}']=track.enc(P['own'][h,k])
                    if k<2: X[f'map_{n}_{k}']=track.enc(P['day'][h,k])
                    if k<2 and (n,k) in spc: X[f'spc_{n}_{k}']=track.enc(spc[(n,k)])
            s=SPC.get((D,1)) or {}
            PX=np.load(GD+'pred_extra.npz',allow_pickle=True); ALL=['torn','torn_ef2plus','hail','hail_2in','wind','wind_65kt','snow_days','ice_days','blizzard_days','hurricane']
            for h,n in enumerate(ALL):
                for k in range(3):
                    X[f'raw_{n}_{k}']=track.enc(P['raw'][h,k]); X[f'map_{n}_{k}']=track.enc(P['day'][h,k])
            for h,n in enumerate(list(PX['names'])):
                for k in range(3): X[f'map_{n}_{k}']=track.enc(PX['day'][h,k])
            track.save(f'{OUT}/trk_{D}.json',{'day':str(D),'saved':'replay','hrrr':str(P['hrrr']),'spc':s.get('issued'),'ec':str(np.load(GD+'pred_gefs.npz',allow_pickle=True)['ec']),'x':X})
        if D<last: script(hs,str(D),'12')               # tomorrow's blend averages with this run, as the live map does
        print('DONE',D,f'gefs {t1-t0:.0f}s total {time.time()-t0:.0f}s',flush=True)
    except (Exception,SystemExit) as e:
        bad+=1; print('FAILED',D,repr(e)); traceback.print_exc(); sys.stdout.flush()
print('finished; failed days:',bad)
