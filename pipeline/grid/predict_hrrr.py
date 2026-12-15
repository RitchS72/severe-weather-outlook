# Applies the newest 2-day HRRR run (00/06/12/18Z) on top of the saved GEFS forecast -> pred.npz
import sys, os, pickle, json, numpy as np, datetime as dt
sys.path.insert(0,'/home/claude/grid'); sys.path.insert(0,'/home/claude/gefs'); sys.path.insert(0,'/home/claude/hrrr')
import gridfeat as G
def logit(p): p=np.clip(p,1e-5,1-1e-5); return np.log(p/(1-p))
HZ=['torn','torn_ef2plus','hail','hail_2in','wind','wind_65kt','snow_days','ice_days','blizzard_days','hurricane']
C=np.load('/home/claude/grid/clim_f16.npz')['clim'].astype(np.float32)
PG=np.load('/home/claude/grid/pred_gefs.npz',allow_pickle=True); gate=PG['gate'].item(); run=dt.date.fromisoformat(str(PG['run']))
DAY=PG['day'].copy(); hrrr_info=''
r,c=np.divmod(G.CELLS,G.M5.shape[1]); CLAT=G.LAT[r].astype(np.float32); CLON=G.LON[c].astype(np.float32)
def finish(HM,n,lead,p,old):   # calibrated odds; averaged with the run from ~24 h earlier when there is one (tested: better)
    CALH=HM.get('calib',{}); CALL=HM.get('calib_lag',{})
    if lead==1 and old is not None and (n,1) in CALL: return CALL[(n,1)].predict(0.65*p+0.35*old)
    return CALH[(n,lead)].predict(p) if (n,lead) in CALH else p
def apply_run(hdate,cyc):
    global hrrr_info
    HM=pickle.load(open('/home/claude/grid/hrrr_models.pkl','rb'))
    # raw HRRR-model odds from earlier runs, kept so today's map can average with the run from ~24 h before
    HIST=pickle.load(open('/home/claude/grid/hrrr_hist.pkl','rb')) if os.path.exists('/home/claude/grid/hrrr_hist.pkl') else {}
    RAW={}
    tnow=dt.datetime.combine(hdate,dt.time(int(cyc)))
    OLD={}
    for key,(tr,raw) in HIST.items():
        if 18<=(tnow-tr).total_seconds()/3600<=30: OLD.update({k:v for k,v in raw.items() if k[0]!='F'})
    import hrrrfeat as HR
    OUT=HR.run_features(hdate,cyc,HR.WINDOWS[cyc])
    NH2=HM.get('n_extra',0); OUT2={}
    if NH2:
        import hrrrfeat2 as H2
        OUT2=H2.run_features2(hdate,cyc,HR.WINDOWS[cyc]) or {}
    from scipy import ndimage
    def key4(doff):   # uh, hail, wind, stp for one valid day of this run
        r=OUT[doff][0]; st=OUT2[doff][0][:,1] if doff in OUT2 else np.zeros(G.NC)
        return np.nan_to_num(np.column_stack([r[:,0],r[:,3],r[:,5],st]),nan=0.0).astype(np.float32)
    FEATS={str(hdate+dt.timedelta(d)):key4(d) for d in OUT}
    def nb5(v):
        a=np.full(G.M5.size,-1e9,np.float32); a[G.CELLS]=v
        return ndimage.maximum_filter(a.reshape(G.M5.shape),5,mode='nearest').ravel()[G.CELLS]
    def slack(doff,vday,mlead):
        k=key4(doff); E=np.zeros((G.NC,10),np.float32)
        E[:,0:4]=np.column_stack([nb5(k[:,j]) for j in range(4)])
        other=[d for d in OUT if d!=doff]
        if other: ko=key4(other[0]); E[:,4]=ko[:,0]; E[:,5]=ko[:,3]
        if mlead==1:
            for key,(tr,raw) in HIST.items():
                if 18<=(tnow-tr).total_seconds()/3600<=30 and ('F',str(vday)) in raw: E[:,6:10]=raw[('F',str(vday))]; break
        return E
    for doff,(row,mlead) in OUT.items():
        vday=hdate+dt.timedelta(doff); i=(vday-run).days
        if not 0<=i<2: continue          # map days 1-2 only (the GEFS lead features we saved cover days 1-3)
        doy=vday.timetuple().tm_yday; a=2*np.pi*doy/365.25
        for (n,lead),m in HM['models'].items():
            if lead!=mlead: continue
            hh=HZ.index(n)
            extra=[np.nan_to_num(OUT2[doff][0],nan=0.0)] if NH2 and doff in OUT2 else ([np.zeros((G.NC,NH2),np.float32)] if NH2 else [])
            base=[np.nan_to_num(row,nan=0.0)]+extra+[PG['xl0'][i]]
            if (n,lead) in HM.get('slack',set()): base=base+[slack(doff,vday,mlead)]
            f=np.column_stack(base+[np.full(G.NC,np.sin(a)),np.full(G.NC,np.cos(a)),CLAT,CLON,logit(C[hh,doy])]).astype(np.float32)
            p=m.predict_proba(f)[:,1]; RAW[(n,str(vday))]=p
            DAY[hh,i]=finish(HM,n,lead,p,OLD.get((n,str(vday))))
            gate[n].setdefault('hrrr',[]); 
            if i+1 not in gate[n]['hrrr']: gate[n]['hrrr'].append(i+1)
    hrrr_info=f'{hdate} {cyc}Z'
    for vd,arr in FEATS.items(): RAW[('F',vd)]=arr
    HIST[f'{hdate} {cyc}']=(tnow,RAW)
    HIST={k:v for k,v in HIST.items() if (tnow-v[0]).total_seconds()<=48*3600}
    pickle.dump(HIST,open('/home/claude/grid/hrrr_hist.pkl','wb'))

pairs=[(dt.date.fromisoformat(sys.argv[k]),sys.argv[k+1]) for k in range(1,len(sys.argv)-1,2)]
if pairs and os.path.exists('/home/claude/grid/hrrr_models.pkl'):
    for hd,cy in sorted(pairs,key=lambda x:(x[0],x[1])):
        try: apply_run(hd,cy)
        except Exception as e: print('hrrr run skipped',hd,cy,e)
HISTF='/home/claude/grid/hrrr_hist.pkl'
# Newer HRRR runs stop covering "today" in the evening. Keep today's last HRRR-based odds instead of dropping back to GEFS.
held=[]
try:
    HM=pickle.load(open('/home/claude/grid/hrrr_models.pkl','rb')); HIST=pickle.load(open(HISTF,'rb')) if os.path.exists(HISTF) else {}
    RUNS=sorted([(tr,raw) for k,(tr,raw) in HIST.items() if not k.startswith('SPC')],key=lambda x:x[0],reverse=True)
    for i in (0,1):
        vday=str(run+dt.timedelta(i))
        for n in HZ:
            if i+1 in gate.get(n,{}).get('hrrr',[]): continue
            src=next(((tr,raw) for tr,raw in RUNS if (n,vday) in raw),None)
            if src is None: continue
            tr,raw=src; hours=(dt.datetime.combine(run+dt.timedelta(i),dt.time(12))-tr).total_seconds()/3600
            lead=1 if hours<=18 else 2          # 12Z/06Z/00Z same day and 18Z the day before are the short lead
            old=next((r2[(n,vday)] for t2,r2 in RUNS if 18<=(tr-t2).total_seconds()/3600<=30 and (n,vday) in r2),None)
            DAY[HZ.index(n),i]=finish(HM,n,lead,raw[(n,vday)],old); gate[n].setdefault('hrrr',[]).append(i+1); held.append((n,i+1))
    if held: print('kept earlier HRRR odds for',sorted({d for _,d in held}))
except Exception as e: print('hold skipped',e)
# blend with SPC's current outlook (tornado, hail): tested 2020-2025, the average beat either alone
spc_info=''; SPCRAW={}
try:
    import spc_live
    HIST=pickle.load(open(HISTF,'rb')) if os.path.exists(HISTF) else {}
    SP=spc_live.day1()
    if SP and SP.get('valid'):
        key=f"SPC {SP['valid']}"
        if SP.get('issued')!='0100' or key not in HIST:      # the late-evening update covers only the rest of the night
            HIST[key]=(dt.datetime.combine(SP['valid'],dt.time(12)),{('S',n):SP[n] for n in ('torn','hail','wind') if n in SP})
        spc_info=f"{SP['valid']} {SP['issued']}"
    HIST={k:v for k,v in HIST.items() if not k.startswith('SPC') or k>=f'SPC {run-dt.timedelta(1)}'}
    pickle.dump(HIST,open(HISTF,'wb'))
    done=set()
    for k,(tr,raw) in HIST.items():
        if not k.startswith('SPC'): continue
        i=(dt.date.fromisoformat(k[4:])-run).days
        if 0<=i<DAY.shape[1]:
            done.add(i)
            for n in ('torn','hail','wind'):
                if ('S',n) not in raw: continue
                SPCRAW[(n,i)]=raw[('S',n)]
                if n!='wind': DAY[HZ.index(n),i]=(DAY[HZ.index(n),i]+raw[('S',n)])/2; gate[n].setdefault('spc',[]).append(i+1)
    SP2=spc_live.day1(day=2)
    if SP2 and SP2.get('valid'):
        i=(SP2['valid']-run).days
        if 0<=i<DAY.shape[1] and i not in done:             # never blend two outlooks into the same day
            for n in ('torn','hail','wind'):
                if n not in SP2: continue
                SPCRAW[(n,i)]=SP2[n]
                if n!='wind': DAY[HZ.index(n),i]=2*DAY[HZ.index(n),i]/3+SP2[n]/3; gate[n].setdefault('spc',[]).append(i+1)
except Exception as e: print('spc skipped',e)
RAWDAY=DAY.copy()          # odds before any track-record correction; this is what the learning step studies
# learn from the track record: after 30+ scored days, nudge today's/tomorrow's odds toward what really happened
adj={}
try:
    LOG=json.load(open('/home/claude/grid/score_log.json'))[-60:]
    for n in ('torn','hail','wind'):
        E=[e[n] for e in LOG if n in e and 'fc_sum' in e[n]]
        if len(E)>=30:
            fc=sum(x.get('fc_sum_raw',x['fc_sum']) for x in E); ob=sum(x['cells_hit'] for x in E)
            if fc>5: adj[n]=float(np.clip(np.sqrt((ob+5)/(fc+5)),0.8,1.25))
    import track
    learned=track.apply(DAY,RAWDAY,HZ,run,SPCRAW)      # tested model blend; takes the place of the simple nudge for that storm type
    adj={n:f for n,f in adj.items() if n not in learned}
    if learned: print('learned blend used for',sorted(learned))
    for n,f in adj.items(): DAY[HZ.index(n),:2]=np.clip(DAY[HZ.index(n),:2]*f,0,1)
    if adj: print('track-record adjustment',adj)
except Exception as e: print('no track-record adjustment',e)
np.savez('/home/claude/grid/pred.npz',day=DAY,wk1=PG['wk1'],wk2=np.zeros_like(PG['wk1']),tmax=PG['tmax'],tmin=PG['tmin'],gate=np.array(gate,dtype=object),run=str(run),hrrr=hrrr_info,spc=spc_info,raw=RAWDAY[:,:8],spcraw=np.array(SPCRAW,dtype=object))
print('pred ready; hrrr',hrrr_info or 'none')
