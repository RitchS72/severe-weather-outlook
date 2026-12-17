# Builds grid/analog.json (analog years in Looking Ahead). Needs the study files in study2 (monthly_all.npz, drv/), which are not kept here.
# Run once a year in December: roll the years forward by one and set J year/fall.
import numpy as np,re,json,base64,sys,warnings; warnings.filterwarnings('ignore'); from scipy import ndimage
O='/home/claude/study2/'; sys.path[:0]=['/home/claude/grid','/home/claude/gefs']; import gridfeat as G
def tabl(f):
    d={}
    for l in open(O+'drv/'+f):
        q=re.sub(r'(-?999\.9+)',r' \1',l).split()
        if len(q)>=13 and re.fullmatch(r'(18|19|20)\d\d',q[0]):
            for m in range(12):
                try: v=float(q[m+1])
                except ValueError: continue
                if abs(v)<90: d.setdefault((int(q[0]),m+1),v)
    return d
def trip(f):
    d={}
    for l in open(O+'drv/'+f):
        q=l.split()
        if len(q)==3 and q[0].isdigit() and abs(float(q[2]))<90: d[int(q[0]),int(q[1])]=float(q[2])
    return d
nino={}
for l in open(O+'nino.csv'):
    q=l.split(',')
    if q[0][:4].isdigit() and float(q[1])>-90: nino[int(q[0][:4]),int(q[0][5:7])]=float(q[1])
for l in open(O+'nino2.txt').read().split('\n')[1:]:
    q=l.split()
    if len(q)==5: nino[int(q[0]),int(q[1])]=float(q[4])
q=tabl('qbo.txt'); u=tabl('u30.txt'); both=[(q[k],u[k]) for k in u if k in q]; a,b=np.polyfit([y for _,y in both],[x for x,_ in both],1); Qb={**{k:a*v+b for k,v in u.items()},**q}
DR={'El Nino':nino,'PDO':tabl('pdo.txt'),'Atlantic':trip('amo.txt'),'QBO':Qb}
YS=np.arange(1950,2027); F=np.full((77,4),np.nan)
for i,y in enumerate(YS):
    for j,d in enumerate(DR.values()):
        v=[d[int(y),m] for m in(9,10,11) if (int(y),m) in d]
        if v: F[i,j]=np.mean(v)
F[:,2]-=np.array([np.nanmean(F[max(0,i-30):i+1,2]) for i in range(77)]); Zs=(F-np.nanmean(F,0))/np.nanstd(F,0); print('this fall',dict(zip(DR,Zs[-1].round(1))))
W=np.array([2,1,1,.5]); N=10
def pick(i): c=np.array([j for j in range(76) if j!=i and np.isfinite(Zs[j]).all()]); d=np.sqrt((W*(Zs[c]-Zs[i])**2).sum(1)); o=np.argsort(d)[:N]; return c[o],d[o]
W0=np.zeros(G.M5.shape,np.float32); W0.ravel()[G.CELLS]=1; w0=np.maximum(ndimage.gaussian_filter(W0,3),.05)
z=np.load(O+'monthly_all.npz'); TP=('tmax','tmin')
def sm(A):
    o=np.full((77,12,G.NC),np.nan,np.float32)
    for y in range(77):
        if not np.isfinite(A[y]).all(1).any(): continue
        g=np.zeros((12,)+G.M5.shape,np.float32); g.reshape(12,-1)[:,G.CELLS]=np.nan_to_num(A[y]); o[y]=(ndimage.gaussian_filter(g,(0,3,3))/w0).reshape(12,-1)[:,G.CELLS]; o[y][~np.isfinite(A[y]).all(1)]=np.nan
    return o
def cor(P,Y,m): x=P[:,m].ravel(); y=Y[:,m].ravel(); k=np.isfinite(x)&np.isfinite(y); return np.corrcoef(x[k],y[k])[0,1]
def gain(P,Y,m,f): return 100*(1-np.nansum((P[:,m]*f-Y[:,m])**2)/np.nansum(Y[:,m]**2))
SE={'Jan-Feb':(0,1),'Mar-May':(2,3,4),'Jun-Aug':(5,6,7),'Sep-Nov':(8,9,10),'Dec':(11,)}; SEA=lambda m:[s for s,v in SE.items() if m in v][0]
c,d=pick(76); w=np.exp(-d/d.mean()); w/=w.sum()
NMK={'torn':'torn','torn_ef2plus':'torn_ef2plus','hail':'hail','wind':'wind','rain_in':'prcp','tmax':'tmax','tmin':'tmin'}; MN={'torn':.02,'torn_ef2plus':.005,'hail':.05,'wind':.1,'prcp':.1}
b64=lambda a:base64.b64encode(np.clip(np.round(a),0,255).astype(np.uint8).tobytes()).decode(); trust={}; rg=np.random.default_rng(0)
out={}; NY={}
for k,src in NMK.items():
    A=sm(z[src])
    if src in('torn','torn_ef2plus','hail','wind'): A[76]=np.nan
    if src in('hail','wind'): A[:5]=np.nan
    full=np.isfinite(A).all((1,2)); ban0={int(j)+1 for j in c}; use=[(wi,int(j)+1) for wi,j in zip(w,c) if full[int(j)+1]]; NY[k]=len(use)
    if k not in trust or len(trust[k])<5:
        sg_=.5 if src=='prcp' else .15; P=[];Y=[]
        for i in range(15,76):
            cc,dd=pick(i); ww=np.exp(-dd/max(dd.mean(),.1)); t=i+1; ban={t,*[int(j)+1 for j in cc]}
            if not full[t]: continue
            def an(x): b=A[[v for v in range(max(0,x-17),min(77,x+18)) if v not in ban and full[v]]].mean(0); return A[x]-b if src in TP else np.clip((A[x]-b)/np.maximum(b,sg_),-1,3)
            ok=[(wi,an(int(j)+1)) for wi,j in zip(ww,cc) if full[int(j)+1]]; s=sum(x for x,_ in ok); P.append(sum(x*y for x,y in ok)/s); Y.append(an(t))
        P=np.array(P,np.float32);Y=np.array(Y,np.float32); trust[k]={}
        for s,m in SE.items():
            m=list(m); r=float(cor(P,Y,m)); ch=float(np.mean([cor(P[rg.permutation(len(P))],Y,m)<r for _ in range(200)])); gn=float(gain(P,Y,m,.4)); trust[k][s]=(round(r,2),round(ch,2),round(gn,1),'some' if r>=.13 and ch>=.95 and gn>.5 else 'slight' if r>=.07 and ch>=.95 and gn>=0 else 'none')
        print(k,len(P),'seasons',trust[k],flush=True)
    out[k]={}; W_=np.array([x for x,_ in use]); W_/=W_.sum()
    for m in range(12):
        av=[];up=[];bs=[]; fm=np.isfinite(A[:,m]).all(1)
        for _,x in use:
            b=A[[v for v in range(max(0,x-17),min(77,x+18)) if v not in ban0 and fm[v]],m].mean(0); v=A[x,m]; av.append(v-b if src in TP else np.clip((v-b)/np.maximum(b,MN[src]),-1,3)); up.append(v>b); bs.append(b)
        a_=np.tensordot(W_,np.array(av),1); rare=np.zeros(G.NC,bool) if src in TP else np.mean(bs,0)<MN[src]; assert np.isfinite(a_).all(),(k,m)
        out[k][m+1]=[b64(np.where(rare,255,np.clip(a_*10+120,0,250) if src in TP else np.clip((1+a_)*50,0,250))),b64(np.sum(up,0))]
J={'year':2027,'fall':2026,'years':[[int(YS[j]),round(100*float(x))] for j,x in zip(c,w)],'n':NY,'trust':{k:{str(m+1):trust[k][SEA(m)][3] for m in range(12)} for k in NMK},'layers':out}
s=json.dumps(J,separators=(',',':')); open(O+'analog.json','w').write(s); print(len(s)/1e6,'MB',NY)
nm=json.load(open('/home/claude/grid/cell_names.json')); v_=lambda k,m:np.frombuffer(base64.b64decode(out[k][m][0]),np.uint8).astype(float)
for k in NMK:
    for m in(1,4):
        v=v_(k,m); r={st:v[[i for i,n in enumerate(nm) if n.endswith(st) and v[i]<255]] for st in('FL','TX','OK','TN','OH','CA','WA','GA','MN')}; g=v[v<255]; pc=np.percentile(g,[1,10,50,90,99]); t=k in TP
        print(k,'month',m,'spread',((pc-120)/10 if t else pc*2).round(1),'rare squares',int((v==255).sum()),{st:(round(float(x.mean()-120)/10,1) if t else round(float(x.mean())*2)) if len(x) else None for st,x in r.items()})