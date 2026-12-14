# Daily refresh: latest GEFS (11 members) + today's 06Z HRRR -> pred.npz, using the saved models.
import sys, os, pickle, json, numpy as np, datetime as dt, time
sys.path.insert(0,'/home/claude/grid'); sys.path.insert(0,'/home/claude/gefs'); sys.path.insert(0,'/home/claude/hurr'); sys.path.insert(0,'/home/claude/hrrr')
import gridfeat as G, gefsfeat as g
t0=time.time()
def logit(p): p=np.clip(p,1e-5,1-1e-5); return np.log(p/(1-p))
HZ=['torn','torn_ef2plus','hail','hail_2in','wind','wind_65kt','snow_days','ice_days','blizzard_days','hurricane']
BANDS={'d1-3':range(1,4),'d4-8':range(4,9)}
C=np.load('/home/claude/grid/clim_f16.npz')['clim'].astype(np.float32)
FM=pickle.load(open('/home/claude/grid/final_models.pkl','rb')); gate=FM['gate']
CAL=pickle.load(open('/home/claude/grid/calib.pkl','rb')) if os.path.exists('/home/claude/grid/calib.pkl') else {}
def latest_run():
    for k in range(3):
        d=dt.date.today()-dt.timedelta(k)
        if g.get(f'{g.LIVE}/gefs.{d:%Y%m%d}/00/atmos/pgrb2bp5/gep10.t00z.pgrb2b.0p50.f384.idx') is not None: return d
    raise SystemExit('no complete GEFS run')
run=dt.date.fromisoformat(sys.argv[1]) if len(sys.argv)>1 else latest_run()
MEMS=['c00']+[f'p{i:02d}' for i in range(1,11)]
XL=np.stack([G.live_cycle(run,m) for m in MEMS]); print('gefs',XL.shape,f'{time.time()-t0:.0f}s',flush=True)
r,c=np.divmod(G.CELLS,G.M5.shape[1]); CLAT=G.LAT[r].astype(np.float32); CLON=G.LON[c].astype(np.float32)
days=[run+dt.timedelta(i) for i in range(15)]; DOY=[d.timetuple().tm_yday for d in days]
# ---- extra models: 5-member GEFS ensemble (days 4-8) and ECMWF (days 3-8)
ENS=pickle.load(open('/home/claude/grid/ens_models.pkl','rb')) if os.path.exists('/home/claude/grid/ens_models.pkl') else {}
A5=XL[:5].astype(np.float32); XENS=np.concatenate([A5.mean(0),A5.std(0)],2)   # c00 + p01-p04, like training
ECM=pickle.load(open('/home/claude/grid/ec_models.pkl','rb')) if os.path.exists('/home/claude/grid/ec_models.pkl') else {}
EC_DAYS={'wind':range(3,9),'hail':range(3,9),'snow_days':range(3,9),'torn':range(4,9),'wind_65kt':range(4,7),'hail_2in':range(3,7)}
XEC=None; ECDATE=None
if ECM:
    try:
        sys.path.insert(0,'/home/claude/ecmwf'); import ecfeat as ECF
        for k in range(0,3):
            dd=run-dt.timedelta(k); xe=ECF.features_live(dd)
            if xe is not None: XEC=xe[2:8]; ECDATE=dd; break
        print('ecmwf run',ECDATE,flush=True)
    except Exception as e: print('ecmwf skipped',e)

DAY=np.zeros((10,8,G.NC),np.float32); WK1=np.zeros((10,G.NC),np.float32)
for h,n in enumerate(HZ):
    PM=np.stack([np.repeat(C[h,DOY[L]][None],len(MEMS),0) for L in range(15)],1)
    for bn,leads in BANDS.items():
        m=FM['models'].get((n,bn))
        if m is None: continue
        for L in leads:
            a=2*np.pi*DOY[L-1]/365.25
            ex=np.column_stack([np.full(G.NC,np.sin(a)),np.full(G.NC,np.cos(a)),CLAT,CLON,np.full(G.NC,L),logit(C[h,DOY[L-1]])]).astype(np.float32)
            for k in range(len(MEMS)):
                pr=m.predict_proba(np.column_stack([XL[k,L-1].astype(np.float32),ex]))[:,1]
                PM[k,L-1]=CAL[(n,bn)].predict(pr) if (n,bn) in CAL else pr
    # days 4-8: model built on the 5-member ensemble average and spread (tested better than one member)
    if n in ENS:
        for L in range(4,9):
            a=2*np.pi*DOY[L-1]/365.25
            ex=np.column_stack([np.full(G.NC,np.sin(a)),np.full(G.NC,np.cos(a)),CLAT,CLON,np.full(G.NC,L),logit(C[h,DOY[L-1]])]).astype(np.float32)
            pr=ENS[n]['model'].predict_proba(np.column_stack([XENS[L-1],ex]))[:,1]; PM[:,L-1]=ENS[n]['calib'].predict(pr)
    # days 3-8: average with the ECMWF model where that tested better
    if XEC is not None and n in ECM:
        for L in EC_DAYS.get(n,[]):
            vday=days[L-1]; Le=(vday-ECDATE).days+1
            if not 3<=Le<=8: continue
            doy=DOY[L-1]; a=2*np.pi*doy/365.25
            f=np.column_stack([np.nan_to_num(XEC[Le-3]),np.ones(G.NC),np.full(G.NC,np.sin(a)),np.full(G.NC,np.cos(a)),CLAT,CLON,np.full(G.NC,Le),logit(C[h,doy])]).astype(np.float32)
            pe=ECM[n]['calib'].predict(ECM[n]['model'].predict_proba(f)[:,1]); PM[:,L-1]=(PM[:,L-1]+pe[None,:])/2
            gate[n].setdefault('ec',[]); 
            if L not in gate[n]['ec']: gate[n]['ec'].append(L)
    DAY[h]=PM[:,:8].mean(0); WK1[h]=(1-np.prod(1-PM[:,0:7],1)).mean(0)
# ---- snow (advisory or worse), freezing rain, EF3+ tornadoes: tested GEFS models, used only on the days where they beat the normal
XM=pickle.load(open('/home/claude/grid/extra_models.pkl','rb')); CXE=np.load('/home/claude/grid/clim_extra_f16.npz')['clim'].astype(np.float32)
XN=['ef3plus','snow_any','frzr']; DX=np.zeros((3,8,G.NC),np.float32); WX=np.zeros((3,G.NC),np.float32)
for h,n in enumerate(XN):
    PM=np.stack([np.repeat(CXE[h,DOY[L]][None],len(MEMS),0) for L in range(8)],1)
    for L in XM['days'][n]:
        bn='d1-3' if L<=3 else 'd4-8'; a=2*np.pi*DOY[L-1]/365.25
        ex=np.column_stack([np.full(G.NC,np.sin(a)),np.full(G.NC,np.cos(a)),CLAT,CLON,np.full(G.NC,L),logit(CXE[h,DOY[L-1]])]).astype(np.float32)
        for k in range(len(MEMS)):
            PM[k,L-1]=XM['calib'][(n,bn)].predict(XM['models'][(n,bn)].predict_proba(np.column_stack([XL[k,L-1].astype(np.float32),ex]))[:,1])
    DX[h]=PM.mean(0); WX[h]=(1-np.prod(1-PM[:,0:7],1)).mean(0)
np.savez('/home/claude/grid/pred_extra.npz',day=DX,wk1=WX,names=np.array(XN),days=np.array([len(XM['days'][n]) for n in XN]))
# hurricane / tropical storm week 1 (coastal cells): GEFS members averaged, then averaged with ECMWF (tested better on 2024-2025)
import hfeat as HF, tropfeat as TF
TM=pickle.load(open('/home/claude/grid/trop_models.pkl','rb')); cells=TM['cells']
CTS=np.load('/home/claude/grid/clim_ts_f16.npz')['clim'].astype(np.float32)
w1=1-np.prod(1-C[9][DOY[:7]],0); t1=1-np.prod(1-CTS[DOY[:7]],0)
XS=[]
for mm in MEMS:
    try: XS.append(HF.live_cycle(run,mm))
    except Exception as e: print('hurr member',mm,e)
ph=TF.predict(TM,'hu',XS,w1[cells]); pt=TF.predict(TM,'ts',XS,t1[cells])
ecx=None
try:
    sys.path.insert(0,'/home/claude/ecmwf'); import ec_hurr as ECH
    for em in (0,1):
        x=ECH.ec_cycle(run,em)
        if np.isfinite(x).all(): ecx=x; break
    if ecx is not None:
        Q=np.load('/home/claude/grid/ec_hu_qmap.npz')
        for ch in range(4): ecx[...,ch]=np.interp(ecx[...,ch],Q['qe'][ch],Q['qg'][ch])
        ph=(ph+TF.predict(TM,'hu',[ecx],w1[cells]))/2; pt=(pt+TF.predict(TM,'ts',[ecx],t1[cells]))/2
except Exception as e: print('ecmwf hurricane skipped',e)
w1[cells]=ph; t1[cells]=pt; WK1[9]=w1; gate['hurricane']['wk1']=True
np.savez('/home/claude/grid/pred_trop.npz',hu_wk1=w1,ts_wk1=t1,ec=ecx is not None)
TT={}
for k,j in (('tmax',12),('tmin',13)):
    TT[k]=np.stack([XL[:,L,:,j].astype(np.float32).mean(0)-FM['bias'][k][L,days[L].month-1] for L in range(15)])
np.savez('/home/claude/grid/pred_gefs.npz',ec=str(ECDATE or ''),day=DAY,wk1=WK1,tmax=TT['tmax'],tmin=TT['tmin'],gate=np.array(gate,dtype=object),run=str(run),xl0=XL[0,:3].astype(np.float32))
print('gefs done',run,f'{time.time()-t0:.0f}s')
