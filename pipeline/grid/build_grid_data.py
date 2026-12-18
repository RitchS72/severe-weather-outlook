# Packs everything the map needs into grid.json (all grids are 0.5-degree cells over the lower 48).
import sys, os, json, base64, glob, numpy as np, datetime as dt, calendar
sys.path.insert(0,'/home/claude/grid'); import gridfeat as G
HZ=['torn','torn_ef2plus','hail','hail_2in','wind','wind_65kt','snow_days','ice_days','blizzard_days','hurricane']
C=(np.load('/home/claude/grid/clim.npy') if os.path.exists('/home/claude/grid/clim.npy') else np.load('/home/claude/grid/clim_f16.npz')['clim'].astype(np.float32)); TN=np.load('/home/claude/grid/tnormals.npz')
run=dt.date.fromisoformat(sys.argv[1]); out_path=sys.argv[2]
pred=np.load('/home/claude/grid/pred.npz',allow_pickle=True) if os.path.exists('/home/claude/grid/pred.npz') else None
def b64(a): return base64.b64encode(np.asarray(a,np.uint8).tobytes()).decode()
RAW={}      # the odds behind each encoded layer, before rounding
def encp(p): s=b64(np.clip(np.round(np.asarray(p)*200),0,255)); RAW[s]=np.asarray(p,np.float32); return s       # percent*2
def enct(f): return b64(np.clip(np.round(np.asarray(f))+60,0,255))         # degF+60
def encn(d): return b64(np.clip(np.round(np.asarray(d)*20),0,255))         # days*20
c2f=lambda c: np.asarray(c)*9/5+32
def doy(d): return d.timetuple().tm_yday
def rng(a,b): return [a+dt.timedelta(i) for i in range((b-a).days+1)]
def clim_p1(h,days): return 1-np.prod(1-C[h,[doy(d) for d in days]],0)
def tnorm(k,days):  # daily normal by month weights
    return np.mean([TN[k][d.month-1] for d in days],0)
days=[run+dt.timedelta(i) for i in range(15)]
win={'wk1':(days[0],days[6]),'wk2':(days[7],days[13]),'wk34':(days[14],days[14]+dt.timedelta(13))}
y1=run.year+(1 if run.month==12 else 0)
mons=[]; m=run.month%12+1; y=run.year+(run.month==12)
for _ in range(12):
    mons.append((dt.date(y,m,1),dt.date(y,m,calendar.monthrange(y,m)[1]))); m=m%12+1; y+= (m==1)
def season(y0,ms):
    a=dt.date(y0 if ms[0]!=12 else y0-1,ms[0],1); e=dt.date(y0,ms[-1],calendar.monthrange(y0,ms[-1])[1]); return a,e
sy=run.year+1
seas={'DJF':season(sy,[12,1,2]),'MAM':season(sy,[3,4,5]),'JJA':season(sy,[6,7,8]),'SON':season(sy,[9,10,11])}
if run.month in (1,2): seas['DJF']=season(run.year,[12,1,2])
L={};S={}
gate=pred['gate'].item() if pred is not None else {}
# temperatures: days 0-9 from the tested GEFS + National Blend mix; months and seasons from the last 15 years plus the El Nino / La Nina effect
# (1996-2026 test: beats the 1991-2020 normal, which has run 1.7 F too cool on highs since 2021)
PT2=pred; TSRC='gefs_t'
if pred is not None and os.path.exists('/home/claude/grid/temp_blend.npz'):
    _t=np.load('/home/claude/grid/temp_blend.npz',allow_pickle=True)
    if str(_t['run'])==str(days[0]): PT2=_t; TSRC='t_nbm' if int(_t['nbm'])>0 else 'gefs_t'
_f=np.load('/home/claude/grid/temp_fix.npz')
try: _n=json.load(open('/home/claude/grid/enso_now.json')); NX=float(np.clip(_n['nino34_3mo']-_f['nino15'][int(_n['months'][-1][5:7])-1],-2.2,2.2))
except Exception: NX=0.
def tout(v,dd):
    o=0
    for d in dd:
        k=(d.year-days[0].year)*12+d.month-days[0].month; m=d.month-1; o=o+_f[v+'_base'][m]+(NX*_f[v+('_n1' if k<=1 else '_n3')][m].astype(np.float32) if k<=3 else 0)
    return o/len(dd)
for i,d in enumerate(days[:8]):
    k=f'day{i}'; L[k]={}; S[k]={}
    for h,n in enumerate(HZ):
        if pred is not None and (i+1) in gate.get(n,{}).get('spc',[]): L[k][n]=encp(pred['day'][h,i]); S[k][n]='hrrr_spc' if (i+1) in gate.get(n,{}).get('hrrr',[]) else 'gefs_spc'
        elif pred is not None and (i+1) in gate.get(n,{}).get('hrrr',[]): L[k][n]=encp(pred['day'][h,i]); S[k][n]='hrrr'
        elif pred is not None and (i+1) in gate.get(n,{}).get('ec',[]): L[k][n]=encp(pred['day'][h,i]); S[k][n]='gefs_ec'
        elif pred is not None and gate.get(n,{}).get('day',0)>=i+1: L[k][n]=encp(pred['day'][h,i]); S[k][n]='gefs'
        else: L[k][n]=encp(C[h,doy(d)]); S[k][n]='normal_fc'
    if pred is not None:
        L[k]['tmax']=enct(c2f(PT2['tmax'][i])); L[k]['tmin']=enct(c2f(PT2['tmin'][i])); S[k]['tmax']=S[k]['tmin']=TSRC
    else:
        L[k]['tmax']=enct(c2f(tnorm('tmax',[d]))); L[k]['tmin']=enct(c2f(tnorm('tmin',[d]))); S[k]['tmax']=S[k]['tmin']='nclim'
for w,(a,b) in win.items():
    L[w]={}; S[w]={}
    for h,n in enumerate(HZ):
        if pred is not None and w in ('wk1','wk2') and gate.get(n,{}).get(w,False): L[w][n]=encp(pred[w][h]); S[w][n]='gefs'
        else: L[w][n]=encp(clim_p1(h,rng(a,b))); S[w][n]='normal_fc' if w!='wk34' else 'normal'
    if pred is not None and w in ('wk1','wk2'):
        j=0 if w=='wk1' else 7
        L[w]['tmax']=enct(c2f(PT2['tmax'][j:j+7].mean(0))); L[w]['tmin']=enct(c2f(PT2['tmin'][j:j+7].mean(0))); S[w]['tmax']=S[w]['tmin']=TSRC
    else:
        for v in('tmax','tmin'): L[w][v]=enct(c2f(tout(v,rng(a,b)))); S[w][v]='tout'
SL_=dict(np.load('/home/claude/grid/severe_lead_out.npz')) if os.path.exists('/home/claude/grid/severe_lead_out.npz') else {}      # tested tornado, hail and wind leans by month
months=[]
for a,b in mons:
    k=a.strftime('%b%Y'); months.append([k,a.strftime('%B %Y')]); L[k]={}; S[k]={}
    for h,n in enumerate(HZ):
        p_=clim_p1(h,rng(a,b)); on=f'{n}_{k}' in SL_; L[k][n]=encp(1-(1-p_)**SL_[f'{n}_{k}'] if on else p_); S[k][n]='lr_sv' if on else 'normal'
    for v in('tmax','tmin'): L[k][v]=enct(c2f(tout(v,rng(a,b)))); S[k][v]='tout'
SL={'DJF':'Winter','MAM':'Spring','JJA':'Summer','SON':'Fall'}; seasons=[]
for k,(a,b) in seas.items():
    seasons.append([k,f"{SL[k]} {a.strftime('%b %Y')} – {b.strftime('%b %Y')}"]); L[k]={}; S[k]={}
    for h,n in enumerate(HZ): L[k][n]=encp(clim_p1(h,rng(a,b))); S[k][n]='normal'
    ms=sorted({d.month for d in rng(a,b)})
    for v in('tmax','tmin'): L[k][v]=enct(c2f(tout(v,rng(a,b)))); S[k][v]='tout'
for mi in range(12):
    k=f'n{mi}'; L[k]={}; S[k]={}; md=rng(dt.date(2023,mi+1,1),dt.date(2023,mi+1,calendar.monthrange(2023,mi+1)[1]))
    for h,n in enumerate(HZ): L[k][n]=encn(C[h,[doy(d) for d in md]].sum(0)); S[k][n]='normal'
    L[k]['tmax']=enct(c2f(TN['tmax'][mi])); L[k]['tmin']=enct(c2f(TN['tmin'][mi])); S[k]['tmax']=S[k]['tmin']='nclim'

# ---------- Snow, freezing rain, EF3+ tornadoes (tested GEFS models where they beat the normal, normals elsewhere) ----------
CXE=np.load('/home/claude/grid/clim_extra_f16.npz')['clim'].astype(np.float32); XN=['ef3plus','snow_any','frzr']
PX=np.load('/home/claude/grid/pred_extra.npz') if os.path.exists('/home/claude/grid/pred_extra.npz') else None
def climx1(h,dd): return 1-np.prod(1-CXE[h,[doy(d) for d in dd]],0)
for h,n in enumerate(XN):
    nd=int(PX['days'][h]) if PX is not None else 0
    for i,d in enumerate(days[:8]):
        k=f'day{i}'
        if PX is not None and i<nd: L[k][n]=encp(PX['day'][h,i]); S[k][n]='gefs'
        else: L[k][n]=encp(CXE[h,doy(d)]); S[k][n]='normal_fc'
    for w,(a_,b_) in win.items():
        if PX is not None and w=='wk1' and n!='ef3plus': L[w][n]=encp(PX['wk1'][h]); S[w][n]='gefs'
        else: L[w][n]=encp(climx1(h,rng(a_,b_))); S[w][n]='normal_fc' if w!='wk34' else 'normal'
    for a_,b_ in mons: k=a_.strftime('%b%Y'); L[k][n]=encp(climx1(h,rng(a_,b_))); S[k][n]='normal'
    for k,(a_,b_) in seas.items(): L[k][n]=encp(climx1(h,rng(a_,b_))); S[k][n]='normal'
    for mi in range(12):
        md=rng(dt.date(2023,mi+1,1),dt.date(2023,mi+1,calendar.monthrange(2023,mi+1)[1])); L[f'n{mi}'][n]=encn(CXE[h,[doy(d) for d in md]].sum(0)); S[f'n{mi}'][n]='normal'
# ---------- Nor'easters and lake-effect snow (tested GEFS models for the next 7-8 days, 1996-2025 records after that) ----------
def full(f):
    z=np.load('/home/claude/grid/'+f); o=np.zeros((366,C.shape[-1]),np.float32); o[:,z['cells']]=z['clim'].astype(np.float32); return o
CL2={'noreaster':full('nor_clim.npz'),'lake_snow':full('lake_clim.npz')}; CLK=np.load('/home/claude/grid/coast_lake.npz',allow_pickle=True) if os.path.exists('/home/claude/grid/coast_lake.npz') else None
if CLK is not None and str(CLK['run'])!=str(days[0]): CLK=None
nor_count=CLK['count'].tolist() if CLK is not None else None
for n,key,nd in(('noreaster','nor',7),('lake_snow','lake',8)):
    cq=lambda dd:1-np.prod(1-np.stack([CL2[n][min(d.timetuple().tm_yday,366)-1] for d in dd]),0)
    for i,d in enumerate(days[:8]):
        on=CLK is not None and i<nd; L[f'day{i}'][n]=encp(CLK[key][i] if on else cq([d])); S[f'day{i}'][n]='coast' if on else 'normal_fc'
    for w,(a_,b_) in win.items():
        on=CLK is not None and w=='wk1'; L[w][n]=encp(1-np.prod(1-CLK[key][:7],0) if on else cq(rng(a_,b_))); S[w][n]='coast' if on else 'normal_fc' if w!='wk34' else 'normal'
    for a_,b_ in mons: k=a_.strftime('%b%Y'); L[k][n]=encp(cq(rng(a_,b_))); S[k][n]='normal'
    for k,(a_,b_) in seas.items(): L[k][n]=encp(cq(rng(a_,b_))); S[k][n]='normal'
    for mi in range(12):
        md=rng(dt.date(2023,mi+1,1),dt.date(2023,mi+1,calendar.monthrange(2023,mi+1)[1])); L[f'n{mi}'][n]=encn(np.sum([CL2[n][d.timetuple().tm_yday-1] for d in md],0)); S[f'n{mi}'][n]='normal'
# ---------- Expected snow in inches ----------
SNN=np.load('/home/claude/grid/snow_norm.npz')['n'].astype(np.float32); encs=lambda v,k:b64(np.clip(np.round(np.nan_to_num(v)*k),0,255)); snow_rng={}      # days: inches*5, longer periods: inches*2
SA=np.load('/home/claude/grid/snow_amount.npz',allow_pickle=True) if os.path.exists('/home/claude/grid/snow_amount.npz') else None
if SA is not None and str(SA['run'])!=str(days[0]): SA=None
if SA is not None:
    for i in range(7):
        q=SA['p'][i]
        if np.isfinite(q).all(): L[f'day{i}']['snow_in']=encs(q[2],5); S[f'day{i}']['snow_in']='snow'; snow_rng[f'day{i}']=[encs(q[0],5),encs(q[4],5)]
    if np.isfinite(SA['week']).all(): L['wk1']['snow_in']=encs(SA['week'],2); S['wk1']['snow_in']='snow'
LR=np.load('/home/claude/grid/long_range.npz') if os.path.exists('/home/claude/grid/long_range.npz') else {}      # months with a tested outlook: share of the usual amount
def lr(kind,k): return (LR[f'{kind}_{k}'].astype(np.float32),str(LR[f'rsrc_{k}']) if kind=='rain' else 'lr_en') if f'{kind}_{k}' in LR else (1.,None)
def snorm(dd): return np.sum([SNN[d.month-1]/calendar.monthrange(d.year,d.month)[1] for d in dd],0)
for w,(a_,b_) in win.items():
    if w!='wk1': L[w]['snow_in']=encs(snorm(rng(a_,b_)),2); S[w]['snow_in']='snow_norm'
for a_,b_ in mons: k=a_.strftime('%b%Y'); f_,c_=lr('snow',k); L[k]['snow_in']=encs(snorm(rng(a_,b_))*f_,2); S[k]['snow_in']=c_ or 'snow_norm'
for k,(a_,b_) in seas.items(): L[k]['snow_in']=encs(snorm(rng(a_,b_)),2); S[k]['snow_in']='snow_norm'
for mi in range(12): L[f'n{mi}']['snow_in']=encs(SNN[mi],2); S[f'n{mi}']['snow_in']='snow_norm'
# ---------- Rain: expected inches, heavy rain (2 in+), flash flooding ----------
RNN=np.load('/home/claude/grid/rain_norm.npz')['n'].astype(np.float32); rain_rng={}; HVC=np.load('/home/claude/grid/heavy_clim.npz')['clim'].astype(np.float32); FFC=np.load('/home/claude/grid/ff_clim.npy').astype(np.float32)
RA=np.load('/home/claude/grid/rain_amount.npz',allow_pickle=True) if os.path.exists('/home/claude/grid/rain_amount.npz') else None
if RA is not None and str(RA['run'])!=str(days[0]): RA=None
def wet(i): return np.nan_to_num(SA['p'][i][2])/12 if SA is not None else 0      # water that is expected to fall as snow
if RA is not None:
    for i in range(7):
        q=RA['p'][i]
        if np.isfinite(q).all(): L[f'day{i}']['rain_in']=encs(np.maximum(q[1]-wet(i),0),20); S[f'day{i}']['rain_in']='rain'; rain_rng[f'day{i}']=[encs(np.maximum(q[0]-wet(i),0),20),encs(np.maximum(q[2]-wet(i),0),20)]
    if np.isfinite(RA['week']).all(): L['wk1']['rain_in']=encs(np.maximum(RA['week']-(np.nan_to_num(SA['week'])/12 if SA is not None else 0),0),5); S['wk1']['rain_in']='rain'
def rnorm(dd): return np.sum([RNN[d.month-1]/calendar.monthrange(d.year,d.month)[1] for d in dd],0)
for w,(a_,b_) in win.items():
    if w!='wk1': L[w]['rain_in']=encs(rnorm(rng(a_,b_)),5); S[w]['rain_in']='rain_norm'
for a_,b_ in mons: k=a_.strftime('%b%Y'); f_,c_=lr('rain',k); L[k]['rain_in']=encs(rnorm(rng(a_,b_))*f_,5); S[k]['rain_in']=c_ or 'rain_norm'
for mi in range(12): L[f'n{mi}']['rain_in']=encs(RNN[mi],5); S[f'n{mi}']['rain_in']='rain_norm'
for n,key,cl_,sn_ in(('rain_heavy','heavy',HVC,'norm_rain'),('flash','flash',FFC,'normal')):
    cq=lambda dd:1-np.prod(1-np.stack([cl_[min(d.timetuple().tm_yday,366)-1] for d in dd]),0)
    q=RA[key].copy() if RA is not None else np.full((7,C.shape[-1]),np.nan)
    if key=='flash': q[3:]=np.where(q[3:]>.15,.15+.4*(q[3:]-.15),q[3:])      # beyond day 3, odds above 15% ran too high in testing
    for i,d in enumerate(days[:8]):
        on=i<7 and np.isfinite(q[i]).all(); L[f'day{i}'][n]=encp(q[i] if on else cq([d])); S[f'day{i}'][n]='rain' if on else 'normal_fc'
    for w,(a_,b_) in win.items():
        on=w=='wk1' and np.isfinite(q).all(); L[w][n]=encp(1-np.prod(1-q,0) if on else cq(rng(a_,b_))); S[w][n]='rain' if on else 'normal_fc' if w!='wk34' else sn_
    for a_,b_ in mons: k=a_.strftime('%b%Y'); f_,c_=lr('rain',k); L[k][n]=encp(1-(1-cq(rng(a_,b_)))**f_); S[k][n]=c_ or sn_      # odds move with the month's rain
    for mi in range(12):
        md=rng(dt.date(2023,mi+1,1),dt.date(2023,mi+1,calendar.monthrange(2023,mi+1)[1])); L[f'n{mi}'][n]=encn(np.sum([cl_[d.timetuple().tm_yday-1] for d in md],0)); S[f'n{mi}'][n]=sn_
# ---------- Tropical storms, NHC live wind chances, El Nino / La Nina ----------
GD='/home/claude/grid/'
CTS=np.load(GD+'clim_ts_f16.npz')['clim'].astype(np.float32)
def clim_ts1(dd): return 1-np.prod(1-CTS[[doy(d) for d in dd]],0)
PT=np.load(GD+'pred_trop.npz',allow_pickle=True) if os.path.exists(GD+'pred_trop.npz') else None
for i,d in enumerate(days[:8]): L[f'day{i}']['named_storm']=encp(CTS[doy(d)]); S[f'day{i}']['named_storm']='normal_fc'
for w,(a,b) in win.items():
    L[w]['named_storm']=encp(clim_ts1(rng(a,b))); S[w]['named_storm']='normal_fc' if w!='wk34' else 'normal'
    if PT is not None:
        for hz,key in (('named_storm','ts'),('hurricane','hu')):
            k=f'{key}_{w}'
            if k in PT.files: L[w][hz]=encp(PT[k]); S[w][hz]='gefs'
for a,b in mons: k=a.strftime('%b%Y'); L[k]['named_storm']=encp(clim_ts1(rng(a,b))); S[k]['named_storm']='normal'
for k,(a,b) in seas.items(): L[k]['named_storm']=encp(clim_ts1(rng(a,b))); S[k]['named_storm']='normal'
for mi in range(12):
    md=rng(dt.date(2023,mi+1,1),dt.date(2023,mi+1,calendar.monthrange(2023,mi+1)[1])); L[f'n{mi}']['named_storm']=encn(CTS[[doy(d) for d in md]].sum(0)); S[f'n{mi}']['named_storm']='normal'
def dec(x): return np.frombuffer(base64.b64decode(x),np.uint8).astype(np.float32)/200
# NHC: chance of tropical-storm-force (34 kt) / hurricane-force (64 kt) winds, used while a storm is active
NH=np.load(GD+'nhc.npz') if os.path.exists(GD+'nhc.npz') else None
nhc_active=False
if NH is not None and bool(NH['active']):
    ref=dt.datetime.fromisoformat(str(NH['ref']))
    if (dt.datetime.utcnow()-ref).total_seconds()<18*3600:
        nhc_active=True; T=[dt.datetime.fromisoformat(t) for t in NH['times']]
        for i,d in enumerate(days[:8]):
            sel=[j for j,t in enumerate(T) if (t-dt.timedelta(hours=12)).date()==d]
            if not sel: continue
            for hz,arr in (('hurricane','i64'),('named_storm','i34')):
                p=NH[arr][sel].max(0); k=f'day{i}'; L[k][hz]=encp(np.maximum(p,dec(L[k][hz]))); S[k][hz]='nhc'
        for hz,arr in (('hurricane','c64'),('named_storm','c34')):
            L['wk1'][hz]=encp(np.maximum(NH[arr],dec(L['wk1'][hz]))); S['wk1'][hz]='nhc'
# El Nino / La Nina
EH=json.load(open(GD+'enso_hu.json')); REGC=np.load(GD+'cell_region.npy')
EN=json.load(open(GD+'enso_now.json')) if os.path.exists(GD+'enso_now.json') else None
def ratio_cells(ph): return np.array([EH['ratio'][r][ph] for r in REGC],np.float32)
hs_y=run.year+(1 if run.month>=12 else 0)
hs=rng(dt.date(hs_y,6,1),dt.date(hs_y,11,30))
enso_seasons=[]
FC=(EN or {}).get('forecast')
if FC and FC.get('use') and FC.get('season'):
    hs=rng(dt.date(FC['season'],6,1),dt.date(FC['season'],11,30)); k='hs_fc'; L[k]={}; S[k]={}
    lab=f"Hurricane season Jun–Nov {FC['season']} (La Niña {round(FC['lanina']*100)}% · Neutral {round(FC['neutral']*100)}% · El Niño {round(FC['elnino']*100)}%)"
    enso_seasons.append([k,lab])
    for hz,base in (('hurricane',clim_p1(9,hs)),('named_storm',clim_ts1(hs))):
        L[k][hz]=encp(sum(FC[ph]*(1-(1-base)**ratio_cells(ph)) for ph in ('lanina','neutral','elnino'))); S[k][hz]='enso'
enso_note=''
if EN is not None:
    x=EN['nino34_3mo']; st='El Niño' if x>=0.5 else 'La Niña' if x<=-0.5 else 'neutral'
    enso_note=f"Niño 3.4 now {x:+.1f}°C ({st}{', strong' if abs(x)>=1.5 else ''})."
    if x>=1.5: enso_note+=f" After the {len(EH['after_strong']['years'])} past strong El Niño winters, the next hurricane season had La Niña {EH['after_strong']['next'].count('lanina')} times and neutral {EH['after_strong']['next'].count('neutral')} times, never El Niño."
    if 6<=run.month<=10:   # tested: in-season El Nino reading improves rest-of-season US landfall odds
        f=f_hu=float(np.clip(np.exp(EH['b']*x),0.5,1.6))
        for a,b in mons:
            if 6<=a.month<=11 and a.year==run.year:
                k=a.strftime('%b%Y')
                for hz,base in (('hurricane',clim_p1(9,rng(a,b))),('named_storm',clim_ts1(rng(a,b)))): L[k][hz]=encp(1-(1-base)**f); S[k][hz]='enso'
        for k,(a,b) in seas.items():
            if k in ('JJA','SON') and a<=dt.date(run.year,11,30) and b>=run:
                for hz,base in (('hurricane',clim_p1(9,rng(a,b))),('named_storm',clim_ts1(rng(a,b)))): L[k][hz]=encp(1-(1-base)**f); S[k][hz]='enso'
# today's EF3+ odds from the experimental violent-tornado model (tested on every day of Jan-Aug 2026); finer steps than the other layers: percent*20
fine={}
if os.path.exists(GD+'violent.npz'):
    V=np.load(GD+'violent.npz',allow_pickle=True)
    if str(V['run'])==str(days[0]): L['day0']['ef3plus']=b64(np.clip(np.round(V['p']*2000),0,255)); S['day0']['ef3plus']='violent'; fine={'day0':['ef3plus']}
    if str(V['run'])==str(days[0]) and 'p2' in V.files: L['day0']['torn_ef2plus']=encp(V['p2']); S['day0']['torn_ef2plus']='violent'
# heavy snow, any snow and freezing rain for today and tomorrow, blended with NOAA's National Blend of Models (tested on Jan-Apr 2026)
if os.path.exists(GD+'winter_blend.npz'):
    V=np.load(GD+'winter_blend.npz',allow_pickle=True)
    if str(V['run'])==str(days[0]):
        for f in V.files:
            if f!='run': k,n=f.split('|'); L[k][n]=encp(V[f]); S[k][n]='nbm'
normal_day0={n:encp(C[h,doy(days[0])]) for h,n in enumerate(HZ)}
normal_day0['named_storm']=encp(CTS[doy(days[0])])
for h,n in enumerate(XN): normal_day0[n]=encp(CXE[h,doy(days[0])])
import os as _os
score=json.load(open('/home/claude/grid/score_log_summary.json')) if _os.path.exists('/home/claude/grid/score_log_summary.json') else {}
# Strong (EF2+) tornadoes and ice storms, days 2-6: the GEFS control run's ingredients (shear, instability, helicity, the warm layer aloft and
# below-freezing ground) against the usual odds. Trained on 2000-2015, tested on 2016-2019: EF2+ +0.35% to +1.4%, ice +3.5% to +10%.
try:
    import daymodel; GL=np.load('/home/claude/grid/gday_live.npz'); DM=np.load('/home/claude/grid/day_model.npz')
    if str(GL['run'])==str(days[0]):
        for i in range(2,7):
            k=f'day{i}'; yd=min(days[i].timetuple().tm_yday,366); x=GL['x'][i-1]
            if not np.isfinite(x[:,0]).all() or k not in S: continue
            for n,mk,h in(('torn_ef2plus','ef2',1),('ice_days','ice',7)):
                if S[k].get(n) in('normal','normal_fc','ef2_fc'): L[k][n]=encp(daymodel.odds(DM,mk,i,x,C[h][yd])); S[k][n]='gday'
        print('days 2-6 strong tornadoes and ice from the GEFS ingredients')
except FileNotFoundError: pass
except Exception as e: print('no GEFS-ingredient days',repr(e))
# Week 2 from the 35-day GEFS (5 members): ingredients against their usual for the time of year, added to the usual odds.
# Trained on 2000-2015, tested on 2016-2019 (208 runs): wind +1.25%, tornadoes +0.78%, 2 in hail +0.54%, 65 kt wind +0.35% (better in 98-100% of resamples).
# Weeks 3-4 did not beat the usual, so they stay on it.
try:
    W5=np.load('/home/claude/grid/w35_live.npz'); WM=np.load('/home/claude/grid/w35_model.npz')
    if str(W5['run'])==str(days[0]) and np.isfinite(W5['mean'][0]).all():
        x=W5['mean'][0].astype(np.float64).copy(); dy=days[0].timetuple().tm_yday
        for i in range(7): x[:,i]=np.log1p(np.clip(x[:,i],0,None))
        hh=np.array([1]+[f(2*np.pi*k*dy/365.25) for k in(1,2,3) for f in(np.sin,np.cos)]); a5=np.clip((x.ravel()-hh@WM['B'])/WM['s'],-4,4).reshape(C.shape[-1],-1)
        sn=np.array([np.sin(2*np.pi*dy/365.25),np.cos(2*np.pi*dy/365.25)]); D5=np.concatenate([a5,a5[:,[0,3,5,7,10]]*sn[0],a5[:,[0,3,5,7,10]]*sn[1]],1)
        for n in('torn','hail_2in','wind','wind_65kt'):
            if f'b_{n}' not in WM.files or S['wk2'].get(n) not in('normal','normal_fc'): continue
            b=WM[f'b_{n}']; u=1-np.prod(1-np.stack([C[HZ.index(n)][min(d.timetuple().tm_yday,366)] for d in rng(*win['wk2'])]),0); u=np.clip(u,1e-6,1-1e-6)
            L['wk2'][n]=encp(1/(1+np.exp(-(np.log(u/(1-u))+D5@b[1:]+b[0])))); S['wk2'][n]='w35'
        print('week 2 from the 35-day GEFS:',sorted(n for n in S['wk2'] if S['wk2'][n]=='w35'))
except FileNotFoundError: pass
except Exception as e: print('no 35-day week 2',repr(e))
# ---------- An outlook for every month ahead: the types that follow tornadoes, hail, wind, snow and the hurricane season ----------
LRR={k:{} for k,_ in months}; LRP={k:{} for k,_ in months}; LRW={k:{} for k,_ in months}
def keep(k,t,r,prev,w):
    q=lambda v:np.round(np.broadcast_to(np.nan_to_num(np.asarray(v,np.float32),nan=1.),(C.shape[-1],))*100); LRR[k][t]=b64(np.clip(q(r),0,255)); LRW[k][t]=int(w)
    if prev is not None: LRP[k][t]=b64(np.clip(q(r)-q(prev)+100,0,255))
def move(k,n,p_,r,src): L[k][n]=encp(1-(1-p_)**np.nan_to_num(r,nan=1.)); S[k][n]=src
# how storm days follow a month's snowfall, by state, 1996-2026: heavy snow days go with the snow ratio to the power 1.2, blizzards 1.4, ice and lake snow .5, nor'easters .35
WP=(('snow_days',1.2,lambda dd:clim_p1(6,dd)),('ice_days',.5,lambda dd:clim_p1(7,dd)),('blizzard_days',1.4,lambda dd:clim_p1(8,dd)),('snow_any',.9,lambda dd:climx1(1,dd)),('frzr',.5,lambda dd:climx1(2,dd)),
    ('noreaster',.35,lambda dd:1-np.prod(1-np.stack([CL2['noreaster'][min(d.timetuple().tm_yday,366)-1] for d in dd]),0)),('lake_snow',.5,lambda dd:1-np.prod(1-np.stack([CL2['lake_snow'][min(d.timetuple().tm_yday,366)-1] for d in dd]),0)))
AH=None      # hurricane season: the analog years and the El Nino / La Nina forecast, half each
try:
    _j=json.load(open(GD+'analog.json')); _h=[_j[q]['hur'] for q in('short','long')]; _r=lambda g:{q:float(np.mean([g(h)[q]/h['est'][q][3] for h in _h])) for q in('us','named')}
    if _h[0]['season']==_h[1]['season']: AH=(_h[0]['season'],_r(lambda h:{q:h['est'][q][0] for q in('us','named')}),_r(lambda h:h['prev']) if all(h.get('prev') for h in _h) else None)
except Exception as e: print('no analog season',e)
for a,b in mons:
    k=a.strftime('%b%Y'); dd=rng(a,b)
    for t in('torn','torn_ef2plus','hail','wind'):
        if f'{t}_{k}' in SL_: keep(k,t,SL_[f'{t}_{k}'],SL_.get(f'prev_{t}_{k}'),SL_[f'w_{t}_{k}'])
    for n,t,p_ in(('ef3plus','torn_ef2plus',climx1(0,dd)),('hail_2in','hail',clim_p1(HZ.index('hail_2in'),dd)),('wind_65kt','wind',clim_p1(HZ.index('wind_65kt'),dd))):
        if f'{t}_{k}' in SL_: move(k,n,p_,SL_[f'{t}_{k}'],'lr_sv')
    if f'rain_{k}' in LR: keep(k,'rain_in',LR[f'rain_{k}'],LR[f'prev_rain_{k}'] if f'prev_rain_{k}' in LR else None,LR[f'w_rain_{k}'])
    if f'snow_{k}' in LR:
        r=LR[f'snow_{k}'].astype(np.float32); keep(k,'snow_in',r,LR[f'prev_snow_{k}'] if f'prev_snow_{k}' in LR else None,LR[f'w_snow_{k}'])
        for n,e,f in WP: move(k,n,f(dd),np.nan_to_num(r,nan=1.)**e,'lr_sn')
    if 6<=a.month<=11:
        en=sum(FC[ph]*ratio_cells(ph) for ph in('lanina','neutral','elnino')) if FC and FC.get('use') and FC.get('season')==a.year else None; an=AH if AH and AH[0]==a.year else None
        for n,p_ in(('hurricane',clim_p1(9,dd)),('named_storm',clim_ts1(dd))):
            g=lambda v:v['us'] if n=='hurricane' else (v['us']+v['named'])/2
            if S[k].get(n)=='enso': r,pv=np.full(C.shape[-1],f_hu),None      # this season, under way: the tested El Nino adjustment made above
            else:
                q=[x for x in(en,g(an[1]) if an else None) if x is not None]; r=np.broadcast_to(sum(q)/len(q) if q else 1.,(C.shape[-1],)); pv=None
                if en is None and an and an[2]: pv=g(an[2])
            if S[k].get(n)!='enso': move(k,n,p_,r,'lr_hu')
            keep(k,n,r,pv,0)
# ---------- The rest of this month (Monthly tab): the week 1 and week 2 forecasts where they have an edge, this month's outlook for the days after ----------
# 2026 test with only the first 3 days of forecasts: beat the usual for tornadoes by 0.7-3.7%, hail 2.4-10%, wind 2.6-9%, more as the month runs out
_e=dt.date(days[0].year,days[0].month,calendar.monthrange(days[0].year,days[0].month)[1]); RD=rng(days[0],_e); nR=len(RD); k0=days[0].strftime('%b%Y'); MR='mrest'; L[MR]={}; S[MR]={}; LRR[MR]={}; LRW[MR]={}
mk=lambda f:(LR[f].astype(np.float32) if f in LR else SL_[f].astype(np.float32) if f in SL_ else 1.)
def daily(n):      # usual odds for each day of the year
    return C[HZ.index(n)][1:] if n in HZ else CXE[XN.index(n)][1:] if n in XN else CTS[1:] if n=='named_storm' else HVC if n=='rain_heavy' else FFC if n=='flash' else CL2[n]
def tilt(n):      # this month's outlook, odds against the usual
    b={'torn':'torn','torn_ef2plus':'torn_ef2plus','ef3plus':'torn_ef2plus','hail':'hail','hail_2in':'hail','wind':'wind','wind_65kt':'wind'}.get(n)
    if b: return mk(f'{b}_{k0}')
    if n in('rain_heavy','flash'): return mk(f'rain_{k0}')
    w={x[0]:x[1] for x in WP}.get(n)
    if w: return mk(f'snow_{k0}')**w
    return f_hu if n in('hurricane','named_storm') and EN is not None and 6<=run.month<=10 else 1.
NOFC=('normal','normal_fc','norm_rain')
haz=lambda p:-np.log1p(-np.clip(p,0,.995))
def live(w,n,h):      # the forecast for a day or week as a running total of odds, or the usual moved by this month's outlook where the forecast has no edge
    return h*np.nan_to_num(tilt(n),nan=1.) if S[w].get(n) in NOFC or n not in L[w] or (n=='ef3plus') else haz(RAW.get(L[w][n],dec(L[w][n])))
for n in HZ+XN+['named_storm','noreaster','lake_snow','rain_heavy','flash']:
    H=haz(np.stack([daily(n)[min(d.timetuple().tm_yday,366)-1] for d in RD])); u=H.sum(0); g=lambda a,b:H[a:b].sum(0); t=np.nan_to_num(tilt(n),nan=1.)
    if nR<7: q=np.minimum(sum(live(f'day{i}',n,H[i]) for i in range(nR)),np.maximum(live('wk1',n,haz(np.stack([daily(n)[min((days[0]+dt.timedelta(i)).timetuple().tm_yday,366)-1] for i in range(7)])).sum(0)),live('day0',n,H[0])))      # never above the whole week
    else:
        q=live('wk1',n,g(0,7))
        if nR>7:
            full2=haz(np.stack([daily(n)[min((days[0]+dt.timedelta(i)).timetuple().tm_yday,366)-1] for i in range(7,14)])).sum(0); m2=min(nR,14); q=q+live('wk2',n,full2)*np.where(full2>0,g(7,m2)/np.maximum(full2,1e-9),(m2-7)/7)
        if nR>14: q=q+g(14,nR)*t
    L[MR][n]=encp(1-np.exp(-q)); S[MR][n]='lr_mr'; LRR[MR][n]=b64(np.clip(np.round(100*(q+1e-4)/(u+1e-4)),0,255)); LRW[MR][n]=1
def amount(n,X,first7,norm,r,kk,dry=None):      # inches: the 7-day forecast, then the usual moved by this month's outlook
    a=norm(RD[:7]); b=norm(RD[7:]) if nR>7 else 0*a
    if X is not None and np.isfinite(X['week']).all():
        wk=np.nan_to_num(X['week'])-(dry if dry is not None else 0)
        if nR<7: s=first7(); wk=wk*np.where(s.sum(0)>0,s[:nR].sum(0)/np.maximum(s.sum(0),1e-6),nR/7)
        v=np.maximum(wk,0)+b*r
    else: v=(a+b)*r
    L[MR][n]=encs(v,kk); S[MR][n]='lr_mr'; us=norm(RD); L.setdefault('mrestn',{})[n]=encs(us,kk); LRR[MR][n]=b64(np.clip(np.round(100*(v+.02)/(us+.02)),0,255)); LRW[MR][n]=1
amount('rain_in',RA,lambda:np.stack([np.maximum(np.nan_to_num(RA['p'][i][1])-wet(i),0) for i in range(7)]),rnorm,np.nan_to_num(mk(f'rain_{k0}'),nan=1.),5,np.nan_to_num(SA['week'])/12 if SA is not None else None)
amount('snow_in',SA,lambda:np.stack([np.nan_to_num(SA['p'][i][2]) for i in range(7)]),snorm,np.nan_to_num(mk(f'snow_{k0}'),nan=1.),2)
for v in('tmax','tmin'):
    f=[c2f(PT2[v][i]) for i in range(min(nR,14))] if pred is not None else [c2f(tout(v,[d])) for d in RD[:14]]
    f+=[c2f(tout(v,[d])) for d in RD[14:]]; L[MR][v]=enct(np.mean(f,0)); S[MR][v]='mr_t'
# self-check (selfcheck.py): a layer that lost to the usual over its last 120 scored days goes back to the usual until it beats it again
try:
    for t in json.load(open(GD+'selfcheck_off.json')).get('off',[]):
        src,k,n=t.split('|')
        if S.get(k,{}).get(n)==src: S[k][n]='normal_fc'; L[k][n]=encp(clim_p1(HZ.index(n),[days[int(k[3:])]]) if k.startswith('day') else clim_p1(HZ.index(n),rng(*win[k])))
except FileNotFoundError: pass
except Exception as e: print('self-check not applied',repr(e))
for k in('DJF','MAM','JJA','SON'): L.pop(k,None); S.pop(k,None)      # seasons are now shown month by month (Looking Ahead)
out={'rain':rain_rng,'snow':snow_rng,'fine':fine,'nor':nor_count,'normal_day0':normal_day0,'score':score,'cells':base64.b64encode(G.CELLS.astype(np.uint16).tobytes()).decode(),'ncol':int(G.M5.shape[1]),'lat0':50.0,'lon0':-125.0,'step':0.5,
     'days':[str(d) for d in days],'win':{k:[str(a),str(b)] for k,(a,b) in win.items()},'months':[[MR,days[0].strftime('Rest of %B %Y')]]+months[:4],'rest':[str(days[0]),str(_e)],'ahead':months,'enso_seasons':enso_seasons,'enso_note':enso_note,'nhc_active':nhc_active,'tc':json.load(open(GD+'tcm.json')) if os.path.exists(GD+'tcm.json') else [],'layers':L,'src':S,'run':str(run),'hrrr':(str(pred['hrrr']) if pred is not None and 'hrrr' in pred.files else ''),'built':dt.datetime.utcnow().strftime('%Y-%m-%dT%H:%MZ'),'names':[n.replace(' County, LA',' Parish, LA') for n in json.load(open('/home/claude/grid/cell_names.json'))]}
_a='/home/claude/grid/analog.json'      # analog years, remade every update by analog_live.py
if os.path.exists(_a): out['analog']=json.load(open(_a))
if os.path.exists(GD+'scorecard.json'): out['score']=json.load(open(GD+'scorecard.json'))
out['lrr'],out['lrp'],out['lrw']=LRR,LRP,LRW      # each month's outlook as % of the usual, its change since a month ago (points + 100), and 1 where the lean is a tested one
json.dump(out,open(out_path,'w'),separators=(',',':'))
print('layers',len(L),'bytes',os.path.getsize(out_path))
