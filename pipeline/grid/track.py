# The map's long-term memory. Runs inside run_hourly.sh.
#   track.py before : scores finished days against SPC storm reports, relearns once a week, fetches the trial models
#   track.py after  : once a day saves that morning's forecasts (the map's own and the trial models') for later scoring
# Trial models: REFS (NOAA's 14-member storm-scale ensemble) and the GEFS machine-learning severe guidance.
# They change the map only after they beat it on days they were not trained on (see learn()).
import sys, os, re, io, csv, json, glob, time, zlib, base64, pickle, datetime as dt, numpy as np
GD='/home/claude/grid/'; ST=os.environ.get('STATE_DIR',GD).rstrip('/')+'/'
HAZ=('torn','hail','wind'); NOM='https://nomads.ncep.noaa.gov/pub/data/nccf/com/'
WARM,EVAL,EVENTS,REFIT=45,30,10,14          # training days before the first test, test days, test days with reports, refit step
def now(): return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
def logit(p): p=np.clip(np.asarray(p,np.float64),1e-4,0.95); return np.log(p/(1-p))
# one byte per cell, on a log-odds scale so small chances keep their detail
def enc(p): return base64.b64encode(zlib.compress(np.clip(np.round((logit(p)+9.3)*20),0,255).astype(np.uint8).tobytes(),9)).decode()
def dec(s): x=np.frombuffer(zlib.decompress(base64.b64decode(s)),np.uint8)/20.0-9.3; return 1/(1+np.exp(-x))
def load(f,d):
    try: return json.load(open(f))
    except Exception: return d
def save(f,o):
    t=f+'.tmp'; json.dump(o,open(t,'w'),separators=(',',':')); os.replace(t,f)
def conv_today(): return (now()-dt.timedelta(hours=12)).date()      # a storm day runs 12 UTC to 12 UTC

# ---------- trial models ----------
def refs(day):
    """Highest hourly REFS neighbourhood chance per map cell for the storm days `day` and `day`+1, from the 00 UTC run."""
    import requests, eccodes
    sys.path[:0]=['/home/claude/hrrr','/home/claude/gefs']; import hrrrfeat as HR
    if HR.CM is None: HR.CM=HR.ensure_map(None)
    S=requests.Session(); last=[0.0]
    def get(u,rg=None):
        for k in range(3):
            time.sleep(max(0,last[0]+0.55-time.time())); last[0]=time.time()       # stay under NOAA's request limit
            try:
                r=S.get(u,headers={'Range':f'bytes={rg[0]}-{rg[1]}'} if rg else {},timeout=40)
                if r.status_code in (200,206): return r.content
                if r.status_code==404: return None
            except requests.RequestException: pass
            time.sleep(2)
        return None
    WANT={'uh75':('MXUPHL','prob >75'),'uh150':('MXUPHL','prob >150'),'w50':('WIND:10 m above ground','prob >25.72'),'z50':('REFC','prob >50')}
    out={}
    for k in (0,1):
        acc={w:[] for w in WANT}
        for f in range(13+24*k,37+24*k):
            u=f'{NOM}refs/prod/refs.{day:%Y%m%d}/00/ensprod/refs.t00z.prob.f{f:02d}.conus.grib2'; t=get(u+'.idx')
            if t is None: continue
            L=t.decode().strip().split('\n'); st=[int(x.split(':')[1]) for x in L]+[None]
            pos={w:next((i for i,x in enumerate(L) if ':'+a+':' in x and b+':' in x),None) for w,(a,b) in WANT.items()}
            for w,i in pos.items():
                if i is None: continue
                if st[i+1] is not None and st[i+1]-st[i]<=300: acc[w].append(np.zeros(HR.G.NC)); continue   # empty field
                b=get(u,(st[i],st[i+1]-1 if st[i+1] else ''))
                if b is None: continue
                h=eccodes.codes_new_from_message(b); v=eccodes.codes_get_values(h); eccodes.codes_release(h)
                if v.size!=HR.CM.size: raise ValueError('REFS grid changed')
                acc[w].append(np.maximum(HR.agg_max(np.where((v<0)|(v>100),0,v)),0)/100)
        for w,a in acc.items():
            if len(a)>=20: out[f'refs_{w}_{k}']=np.max(a,0)
    return out
def mlp(day):
    """NOAA's GEFS machine-learning tornado, hail and wind odds for storm days `day` to `day`+2."""
    import requests, eccodes
    sys.path.insert(0,GD); import gridfeat as G
    r,c=np.divmod(G.CELLS,G.M5.shape[1]); la,lo=G.LAT[r],G.LON[c]+360; out={}
    for n,t in (('torn','tor'),('hail','hail'),('wind','wind')):
        for k in (0,1,2):
            u=f'{NOM}spc_post/prod/spc_post.{day:%Y%m%d}/gefs_mlp/spc_post.t00z.gefsmlp_{t}_std.f{36+24*k:03d}.grib2'
            try: q=requests.get(u,timeout=40)
            except requests.RequestException: continue
            time.sleep(0.5)
            if q.status_code!=200: continue
            h=eccodes.codes_new_from_message(q.content); ni,nj=eccodes.codes_get(h,'Ni'),eccodes.codes_get(h,'Nj')
            v=eccodes.codes_get_values(h).reshape(nj,ni); y=eccodes.codes_get_array(h,'latitudes').reshape(nj,ni)[:,0]; x=eccodes.codes_get_array(h,'longitudes').reshape(nj,ni)[0]; eccodes.codes_release(h)
            v=np.where((v<0)|(v>100),0,v)/100
            if y[0]>y[-1]: y=y[::-1]; v=v[::-1]
            from scipy.interpolate import RegularGridInterpolator as R
            out[f'mlp_{n}_{k}']=np.clip(R((y,x),v,bounds_error=False,fill_value=0)((la,lo)),0,1)
    return out
def cells():
    sys.path.insert(0,GD); import gridfeat as G
    r,c=np.divmod(G.CELLS,G.M5.shape[1]); return G.LAT[r],G.LON[c]
def snap_due():
    t=now(); return dt.timedelta(hours=12,minutes=30)<=t-dt.datetime.combine(t.date(),dt.time())<=dt.timedelta(hours=21) and not os.path.exists(f'{ST}trk_{t.date()}.json')
def fetch():
    use={n for n,m in load(ST+'learned.json',{}).get('use',{}).items() if any(not c.startswith('spc') for c in m['cols'])}      # SPC comes with every build
    if not (snap_due() or use): return
    day=now().date(); f=GD+'cand.pkl'
    if now().hour<6: day-=dt.timedelta(1)
    old=pickle.load(open(f,'rb')) if os.path.exists(f) else {}
    if old.get('day')==str(day) and len(old['x'])>=15: return
    X={}
    for fn in (mlp,refs):
        try: X.update(fn(day))
        except Exception as e: print('trial model skipped',fn.__name__,e)
    pickle.dump({'day':str(day),'x':X},open(f,'wb')); print('trial models',day,len(X),'fields')

# ---------- daily record ----------
def snapshot():
    if not snap_due(): return
    P=np.load(GD+'pred.npz',allow_pickle=True)
    if 'raw' not in P.files: return
    run=dt.date.fromisoformat(str(P['run'])); day=now().date(); off=(day-run).days
    if not 0<=off<=1 or off+1 not in P['gate'].item()['wind'].get('hrrr',[]): return      # wait until today's map has HRRR in it
    HZ=['torn','torn_ef2plus','hail','hail_2in','wind']; X={}; spc=P['spcraw'].item()
    for n in HAZ:
        for k in range(0,8-off):
            X[f'raw_{n}_{k}']=enc(P['raw'][HZ.index(n),k+off])
            if k<2: X[f'map_{n}_{k}']=enc(P['day'][HZ.index(n),k+off])
            if (n,k+off) in spc and k<2: X[f'spc_{n}_{k}']=enc(spc[(n,k+off)])
    C=pickle.load(open(GD+'cand.pkl','rb')) if os.path.exists(GD+'cand.pkl') else {}
    if C.get('day')==str(day): X.update({k:enc(v) for k,v in C['x'].items()})
    save(f'{ST}trk_{day}.json',{'day':str(day),'saved':now().strftime('%Y-%m-%dT%H:%MZ'),'hrrr':str(P['hrrr']),'x':X}); print('saved morning forecasts',day,len(X))

# ---------- scoring ----------
def reports(day,kind):
    import urllib.request, urllib.error
    u=f'https://www.spc.noaa.gov/climo/reports/{day:%y%m%d}_rpts_filtered_{kind}.csv'
    try: t=urllib.request.urlopen(u,timeout=40).read().decode('latin-1')
    except Exception: return None
    if 'Lat' not in t: return None
    P=[]
    for r in csv.reader(io.StringIO(t)):
        try: P.append((float(r[5]),float(r[6])))
        except Exception: pass
    return P
def observe():
    """Storm reports per day. Each day is re-read until it is 5 days old, because late reports keep arriving."""
    la,lo=cells(); T=conv_today(); n=0; changed=False; years={}
    for b in range(1,6):
        d=T-dt.timedelta(b)
        if not os.path.exists(f'{ST}trk_{d}.json') and not os.path.exists(f'{ST}trk_{d-dt.timedelta(1)}.json'): continue
        f=f'{ST}obs_{d.year}.json'; O=years.setdefault(f,load(f,{})); e={}
        for k in HAZ:
            P=reports(d,k)
            if P is None: break
            y=np.zeros(len(la),bool)
            for a,o in P: y|=((la-a)*111)**2+((lo-o)*111*np.cos(np.radians(a)))**2<=1600     # 25 miles
            e[k]=[len(P),np.flatnonzero(y).tolist()]
        if len(e)==3 and O.get(str(d))!=e: O[str(d)]=e; changed=True; save(f,O)
    return changed
def observations():
    O={}
    for f in sorted(glob.glob(ST+'obs_*.json'))[-2:]: O.update(load(f,{}))
    return O
def score():
    O=observations(); log={e['day']:e for e in load(GD+'score_log.json',[])}
    clim=np.load(GD+'clim_f16.npz')['clim']; H={'torn':0,'hail':2,'wind':4}
    for day,o in sorted(O.items())[-10:]:
        t=load(f'{ST}trk_{day}.json',None)
        if not t: continue
        e={'day':day}; doy=dt.date.fromisoformat(day).timetuple().tm_yday
        for n in HAZ:
            p=dec(t['x'][f'map_{n}_0']); raw=dec(t['x'][f'raw_{n}_0']); y=np.zeros(len(p)); y[o[n][1]]=1
            e[n]={'reports':o[n][0],'cells_hit':int(y.sum()),'fc_sum':float(p.sum()),'fc_sum_raw':float(raw.sum()),'brier':float(np.mean((p-y)**2)),'brier_normal':float(np.mean((clim[H[n],doy].astype(float)-y)**2)),'src':'morning'}
        log[day]=e
    L=sorted(log.values(),key=lambda e:e['day']); json.dump(L,open(GD+'score_log.json','w'),indent=0); S={}
    for k in HAZ:
        E=[e[k] for e in L[-30:] if k in e and 'brier_normal' in e[k]]
        if E:
            b,bn=(np.mean([x[c] for x in E]) for c in ('brier','brier_normal'))
            S[k]={'days':len(E),'skill':round(float(1-b/bn),3) if bn>0 else None,'hits':int(sum(x['cells_hit'] for x in E))}
    json.dump(S,open(GD+'score_log_summary.json','w'))

# ---------- learning ----------
MODELS={'own':[],'spc':['spc'],'mlp':['mlp'],'refs':['refs'],'all':['spc','mlp','refs']}
def columns(model,n,k):
    c=[]
    for m in MODELS[model]:
        if m=='refs': c+= [f'refs_{w}_{k}' for w in (('w50','z50') if n=='wind' else ('uh75','uh150'))] if k<2 else [None]
        else: c.append(f'{m}_{n}_{k}' if not (m=='spc' and k>1) else None)
    return c
sig=lambda p: logit(np.maximum(p,0.002))-logit(0.002)          # 0 when a model shows nothing
def design(raw,cols): return np.column_stack([np.ones(len(raw)),logit(raw)+4]+[sig(c) for c in cols])
def fit(X,L,y,w):
    from scipy.optimize import minimize
    tot=max(y@w,1.0); lam=np.r_[2.0,20.0,np.full(X.shape[1]-2,5.0)]
    def f(b):
        z=L+X@b; p=1/(1+np.exp(-z)); return (w@(np.logaddexp(0,z)-y*z)+lam@(b*b))/tot,(X.T@(w*(p-y))+2*lam*b)/tot
    return minimize(f,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',bounds=[(-1,1),(-.5,.5)]+[(0,1.2)]*(X.shape[1]-2)).x
def shift(X,b): return np.clip(X@b,-0.9,0.9)                   # never move the odds more than about 2.5 times
def learn(force=False):
    A=load(ST+'learned.json',{}); T=str(now().date())
    if not force and A.get('day') and (now().date()-dt.date.fromisoformat(A['day'])).days<7: return
    O=observations(); days=[d for d in sorted(O) if d>=str(now().date()-dt.timedelta(400))]
    if len(days)<WARM+EVAL: return
    use={}; tests={}; rng=np.random.default_rng(0); TR={}
    for d in days:
        for k in (0,1,2):
            i=str(dt.date.fromisoformat(d)-dt.timedelta(k))
            if i not in TR: TR[i]=load(f'{ST}trk_{i}.json',{}).get('x',{})
    for n in HAZ:
        for k in (0,1,2):
            best=None
            for m in MODELS:
                cols=columns(m,n,k)
                if None in cols or (m=='own' and k==2): continue
                D=[]
                for d in days:
                    x=TR[str(dt.date.fromisoformat(d)-dt.timedelta(k))]
                    if f'raw_{n}_{k}' not in x or any(c not in x for c in cols): continue
                    raw=dec(x[f'raw_{n}_{k}']); X=design(raw,[dec(x[c]) for c in cols]); y=np.zeros(len(raw)); y[O[d][n][1]]=1
                    D.append((X.astype(np.float32),logit(raw),y))
                if len(D)<WARM+EVAL: continue
                def train(Q):     # quiet cells are thinned 8 to 1 and weighted back up
                    P=[]
                    for j,(X,L,y) in enumerate(Q):
                        q=(L<-5)&(y==0)&(X[:,2:].sum(1)==0); s=~q|(np.arange(len(y))%8==j%8); P.append((X[s],L[s],y[s],np.where(q[s],8.0,1.0)))
                    return fit(*(np.concatenate([p[c] for p in P]).astype(np.float64) for c in range(4)))
                G=[]; ev=0
                for s in range(WARM,len(D),REFIT):      # always tested on days later than the ones it learned from
                    b=train(D[:s])
                    for X,L,y in D[s:s+REFIT]:
                        z=L+shift(X,b); G.append((np.sum(np.logaddexp(0,L)-y*L),np.sum(np.logaddexp(0,z)-y*z))); ev+=y.any()
                G=np.array(G); gain=1-G[:,1].sum()/G[:,0].sum(); B=[G[i:i+3].sum(0) for i in range(0,len(G),3)]; B=np.array(B)
                R=B[rng.integers(0,len(B),(2000,len(B)))].sum(1); sure=float(np.mean(R[:,1]<R[:,0]))
                # simpler options are tried first, so a trial model must clearly beat them to be used
                tests[f'{n}_{k}_{m}']={'days':len(G),'event_days':int(ev),'gain':round(float(gain),4),'sure':round(sure,3)}
                if len(G)>=EVAL and ev>=EVENTS and gain>=0.01 and sure>=0.99 and (best is None or gain>best[0]+0.005): best=(gain,m,cols,D,train)
            if best: use[f'{n}_{k}']={'model':best[1],'cols':best[2],'b':[round(float(v),5) for v in best[4](best[3])],'gain':round(float(best[0]),4)}
    save(ST+'learned.json',{'day':T,'scored_days':len(days),'use':use,'tests':tests}); print('learning:',len(days),'days; in use:',{k:(v['model'],v['gain']) for k,v in use.items()} or 'nothing yet')
def apply(DAY,RAW,HZ,run,spc):
    """Applies whatever learn() has proven. Returns the storm types it changed."""
    use=load(ST+'learned.json',{}).get('use',{}); done=set()
    if not use: return done
    C=pickle.load(open(GD+'cand.pkl','rb')) if os.path.exists(GD+'cand.pkl') else {'day':'','x':{}}
    T=(now()-dt.timedelta(hours=6)).date()
    for key,m in use.items():
        n,k=key.rsplit('_',1); k=int(k); i=(T-run).days+k
        if not 0<=i<DAY.shape[1]: continue
        X=[]
        for c in m['cols']:
            if c.startswith('spc'): X.append(spc.get((n,i)))
            else: X.append(C['x'].get(c) if C['day']==str(T) else None)
        if any(x is None for x in X): continue
        raw=np.asarray(RAW[HZ.index(n),i],float); z=logit(raw)+shift(design(raw,X),np.array(m['b'])); p=1/(1+np.exp(-z)); DAY[HZ.index(n),i]=np.where(raw<1e-4,raw,p); done.add(n)
    return done
if __name__=='__main__':
    def step(f):
        try: return f()
        except Exception as e: print(f.__name__,'skipped:',repr(e))
    if sys.argv[1]=='before':
        step(observe); step(score); step(learn); step(fetch)
    else: step(snapshot)
