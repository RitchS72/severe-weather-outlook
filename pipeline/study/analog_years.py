# Study behind analog.json and hurr_hist.json, cells in the order they were run. Needs study files (monthly_all.npz, drv/, hurdat.txt) that are not kept here.
# To refresh in December: roll the years forward by one.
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
c,d=pick(76); w=np.exp(-d/d.mean()); w/=w.sum(); print([(int(YS[j]),round(float(x),2),dict(zip(DR,Zs[j].round(1)))) for j,x in zip(c,w)])
NMK={'torn':'torn','torn_ef2plus':'torn_ef2plus','hail':'hail','wind':'wind','rain_in':'prcp','tmax':'tmax','tmin':'tmin'}; MN={'torn':.02,'torn_ef2plus':.005,'hail':.05,'wind':.1,'prcp':.1}
b64=lambda a:base64.b64encode(np.clip(np.round(a),0,255).astype(np.uint8).tobytes()).decode(); out={}; trust={}; rg=np.random.default_rng(0)
for k,src in NMK.items():
    A=sm(z[src])
    if src in('torn','torn_ef2plus','hail','wind'): A[76]=np.nan
    if src in('hail','wind'): A[:5]=np.nan
    full=np.isfinite(A).all((1,2)); sg_=.5 if src=='prcp' else .15; P=[];Y=[]
    for i in range(15,76):
        cc,dd=pick(i); ww=np.exp(-dd/max(dd.mean(),.1)); t=i+1; ban={t,*[int(j)+1 for j in cc]}
        if not full[t]: continue
        def an(x): b=A[[v for v in range(max(0,x-17),min(77,x+18)) if v not in ban and full[v]]].mean(0); return A[x]-b if src in TP else np.clip((A[x]-b)/np.maximum(b,sg_),-1,3)
        ok=[(wi,an(int(j)+1)) for wi,j in zip(ww,cc) if full[int(j)+1]]; s=sum(x for x,_ in ok); P.append(sum(x*y for x,y in ok)/s); Y.append(an(t))
    P=np.array(P,np.float32);Y=np.array(Y,np.float32); trust[k]={}
    for s,m in SE.items():
        m=list(m); r=float(cor(P,Y,m)); ch=float(np.mean([cor(P[rg.permutation(len(P))],Y,m)<r for _ in range(200)])); gn=float(gain(P,Y,m,.4)); trust[k][s]=(round(r,2),round(ch,2),round(gn,1),'some' if r>=.13 and ch>=.95 and gn>.5 else 'slight' if r>=.07 and ch>=.95 and gn>=0 else 'none')
    print(k,len(P),'seasons',trust[k],flush=True); ban={int(j)+1 for j in c}; out[k]={}
    for m in range(12):
        av=[];up=[];bs=[]
        fm=np.isfinite(A[:,m]).all(1)
        for j in c:
            x=int(j)+1; b=A[[v for v in range(max(0,x-17),min(77,x+18)) if v not in ban and fm[v]],m].mean(0); v=A[x,m]; av.append(v-b if src in TP else np.clip((v-b)/np.maximum(b,MN[src]),-1,3)); up.append(v>b); bs.append(b)
        a_=np.tensordot(w,np.array(av),1); rare=np.zeros(G.NC,bool) if src in TP else np.mean(bs,0)<MN[src]; assert np.isfinite(a_).all(),(k,m)
        out[k][m+1]=[b64(np.where(rare,255,np.clip(a_*10+120,0,250) if src in TP else np.clip((1+a_)*50,0,250))),b64(np.sum(up,0))]
    del A,P,Y
J={'year':2027,'fall':2026,'years':[[int(YS[j]),round(100*float(x))] for j,x in zip(c,w)],'trust':{k:{str(m+1):trust[k][SEA(m)][3] for m in range(12)} for k in NMK},'layers':out}
s=json.dumps(J,separators=(',',':')); open(O+'analog.json','w').write(s); print(len(s)/1e6,'MB')
nm=json.load(open('/home/claude/grid/cell_names.json')); v_=lambda k,m:np.frombuffer(base64.b64decode(out[k][m][0]),np.uint8).astype(float)
for k in('torn','wind','rain_in','tmax'):
    for m in(1,4): v=v_(k,m); r={st:v[[i for i,n in enumerate(nm) if n.endswith(st) and v[i]<255]] for st in('FL','TX','OK','TN','OH','CA','WA','GA','MN')}; print(k,'month',m,{st:(round(float(x.mean()-120)/10,1) if k=='tmax' else round(float(x.mean())*2)) if len(x) else None for st,x in r.items()})

# ---- next cell ----
import numpy as np,re,warnings,sys; warnings.filterwarnings('ignore')
need=[n for n in('DR','tabl','trip','G') if n not in globals()]; print('missing',need)
O='/home/claude/study2/'; L=open(O+'hurdat.txt').read().split('\n'); print(L[0],L[1],[l for l in L if re.match(r'(AL|EP|CP)\d{6}',l)][-1])
# Atlantic storms: season, peak wind, ACE, US lower-48 landfalls as hurricane / tropical storm
S={}; cur=None
for l in L:
    if re.match(r'[A-Z]{2}\d{6},',l): cur=l[:8] if l[:2]=='AL' else None; y=int(l[4:8]); continue
    if not cur or len(l)<40: continue
    p=[x.strip() for x in l.split(',')]; la=float(p[4][:-1]); lo=-float(p[5][:-1]) if p[5][-1]=='W' else float(p[5][:-1]); w=float(p[6]); st=p[3]; hh=p[1]
    s=S.setdefault(cur,dict(y=y,w=0,ace=0,hl=[],tl=[],n=0)); tr=st in('HU','TS','SS'); s['w']=max(s['w'],w if tr else 0)
    if tr and w>=34 and hh in('0000','0600','1200','1800'): s['ace']+=w*w/1e4
    us=24.3<=la<=47 and -97.7<=lo<=-66.9 and not(la<25.9 and lo<-97.5) and not(la<24.4) and not(la<27.8 and -79.6<lo)
    if p[2]=='L' and us: (s['hl'] if st=='HU' else s['tl']).append((la,lo,w))
yr=np.arange(1950,2026); C={k:np.zeros(len(yr)) for k in('named storms','hurricanes','major hurricanes','ACE','US hurricane landfalls','Gulf Coast hurricanes','Florida-to-Maine Atlantic hurricanes')}
for s in S.values():
    i=s['y']-1950
    if not 0<=i<len(yr): continue
    C['named storms'][i]+=s['w']>=34; C['hurricanes'][i]+=s['w']>=64; C['major hurricanes'][i]+=s['w']>=96; C['ACE'][i]+=s['ace']; C['US hurricane landfalls'][i]+=bool(s['hl'])
    C['Gulf Coast hurricanes'][i]+=any(b<-81.6 and a<31 for a,b,_ in s['hl']); C['Florida-to-Maine Atlantic hurricanes'][i]+=any(not(b<-81.6 and a<31) for a,b,_ in s['hl'])
print({k:(v.mean().round(2),int((v==0).sum())) for k,v in C.items()}); print('landfalls 1976-82',C['US hurricane landfalls'][26:33],'(no landfall marks in NOAA file those years)')
miss=np.isin(yr,range(1971,1983))&(C['US hurricane landfalls']==0)
D={'El Nino':DR['El Nino'],'PDO':DR['PDO'],'Atlantic':DR['Atlantic'],'QBO':DR['QBO']}; from scipy.stats import spearmanr
def feats(mo,off):
    F=np.array([[np.mean([d[y+off,m] for m in mo if (y+off,m) in d] or [np.nan]) for d in D.values()] for y in range(1950,2028)]); F[:,2]-=np.array([np.nanmean(F[max(0,i-30):i+1,2]) for i in range(len(F))]); return (F-np.nanmean(F,0))/np.nanstd(F,0)
LD={'fall before (Sep-Nov)':((9,10,11),-1),'spring (Mar-May)':((3,4,5),0),'early summer (Jun-Jul)':((6,7),0),'during season (Aug-Oct, upper limit)':((8,9,10),0)}
WT={'all four':[2,1,1,.5],'El Nino only':[1,0,0,0],'El Nino+Atlantic':[1,0,1,0]}; rg=np.random.default_rng(0); RS={}
for ln,(mo,off) in LD.items():
    Z=feats(mo,off)
    for wn,W in WT.items():
        W=np.array(W,float); o=[]
        for k,v in C.items():
            ok=np.isfinite(Z[:len(yr)][:,W>0]).all(1)&~(miss if 'land' in k or 'Coast' in k or 'Maine' in k else False); P=[];Y=[];B=[]
            for i in np.flatnonzero(ok):
                c=np.flatnonzero(ok&(np.arange(len(yr))!=i)); dd=np.sqrt((W*(Z[c]-Z[i])**2)[:,W>0].sum(1)); q=np.argsort(dd)[:10]; w=np.exp(-dd[q]/dd[q].mean()); near=lambda x,ex:np.mean([v[j] for j in range(max(0,x-17),min(len(yr),x+18)) if ok[j] and j not in ex]); ex={i,*c[q]}
                P.append(np.average([v[j]/max(near(j,ex),.1) for j in c[q]],weights=w)); Y.append(v[i]/max(near(i,ex),.1))
            P,Y=np.array(P),np.array(Y); r=np.corrcoef(P,Y)[0,1]; ch=np.mean([np.corrcoef(rg.permutation(P),Y)[0,1]<r for _ in range(1000)]); g=100*(1-((1+.5*(P-1)-Y)**2).sum()/((1-Y)**2).sum()); o.append(f'{k}: r {r:.2f} ({ch:.0%}) error {-g:+.0f}%'); RS[ln,wn,k]=(r,ch,g)
        print('\n',ln,'|',wn,'n',ok.sum(),'\n    '+'\n    '.join(o))
Z=feats((9,10,11),-1); i=77; dd=np.sqrt((np.array([2,1,1,.5])*(Z[:76]-Z[i])**2).sum(1)); q=np.argsort(np.where(np.isfinite(dd),dd,99))[:10]
print('\nseasons after the falls most like 2026:'); [print(yr[j],{k:round(float(v[j]),0) for k,v in C.items()}) for j in q]; print('their mean vs 1991-2020',{k:(round(float(v[q].mean()),1),round(float(v[41:71].mean()),1)) for k,v in C.items()})

# ---- next cell ----
from scipy import ndimage
# hurricanes 1976-82 that NOAA's file doesn't mark as landfalls, from the user's own landfall tracker: Belle 76, Babe 77, Bob/David/Frederic 79, Allen 80
for y,g_,e_ in((1976,0,1),(1977,1,0),(1979,2,1),(1980,1,0)): i=y-1950; C['US hurricane landfalls'][i]=g_+e_; C['Gulf Coast hurricanes'][i]=g_; C['Florida-to-Maine Atlantic hurricanes'][i]=e_
def test(Z,W,v,ok,N=10,sh=.5,nperm=1000):
    W=np.array(W,float); n=len(v); ok=ok&np.isfinite(Z[:n][:,W>0]).all(1); P=[];Y=[]
    for i in np.flatnonzero(ok):
        c=np.flatnonzero(ok&(np.arange(n)!=i)); dd=np.sqrt((W*(Z[c]-Z[i])**2)[:,W>0].sum(1)); q=np.argsort(dd)[:N]; w=np.exp(-dd[q]/dd[q].mean()); ex={i,*c[q]}
        near=lambda x:np.mean([v[j] for j in range(max(0,x-17),min(n,x+18)) if ok[j] and j not in ex],0); b=[np.maximum(near(j),.1*max(v[ok].mean(),1e-9)) for j in c[q]]; P.append(np.average([np.clip(v[j]/bb,0,4) for j,bb in zip(c[q],b)],axis=0,weights=w)); Y.append(np.clip(v[i]/np.maximum(near(i),.1*v[ok].mean()),0,4))
    P,Y=np.array(P),np.array(Y); cr=lambda a,b:np.corrcoef(a.ravel(),b.ravel())[0,1]; r=cr(P,Y); ch=np.mean([cr(P[rg.permutation(len(P))],Y)<r for _ in range(nperm)]); m=P.mean(0); return round(r,2),f'{ch:.0%}',f'error {-100*(1-((1+sh*(P-1)-Y)**2).sum()/((1-Y)**2).sum()):+.0f}%'
all_=np.ones(len(yr),bool)
print('US landfalls with 1976-82 filled in, all 76 seasons')
for ln in list(LD)[:3]:
    Z=feats(*LD[ln])
    for wn,W in WT.items(): print(' ',ln,wn,{k:test(Z,W,C[k],all_) for k in list(C)})
# where storms went: 1 = a tropical storm / hurricane passed within about 60 miles of the square that season
r_,c_=np.divmod(G.CELLS,G.M5.shape[1]); CL,CO=50-.5*r_,-125+.5*c_; TS=np.zeros((76,G.NC),np.float32); HU=TS.copy(); cur=None; last=None
for l in L:
    if re.match(r'[A-Z]{2}\d{6},',l): cur=int(l[4:8])-1950 if l[:2]=='AL' else None; last=None; a_t=np.zeros(G.NC,bool); continue
    if cur is None or not 0<=cur<76 or len(l)<40: continue
    p=[x.strip() for x in l.split(',')]; la=float(p[4][:-1]); lo=-float(p[5][:-1]) if p[5][-1]=='W' else float(p[5][:-1]); w=float(p[6]); tr=p[3] in('HU','TS','SS')
    if last is not None and abs(lo-last[1])<8:
        for f in np.linspace(0,1,7):
            a=last[0]+f*(la-last[0]); b=last[1]+f*(lo-last[1]); ww=last[2]+f*(w-last[2])
            if ww<34 or not(tr or last[3]) or not(22<a<52 and -108<b<-60): continue
            k=np.hypot((CL-a)*111,(CO-b)*111*np.cos(np.radians(a)))<=100; TS[cur]+=0; new=k&~a_t; TS[cur][new]+=1; a_t|=k
            if ww>=64: HU[cur][k]=1
    last=(la,lo,w,tr)
W0=np.zeros(G.M5.shape,np.float32); W0.ravel()[G.CELLS]=1; w0=np.maximum(ndimage.gaussian_filter(W0,3),.05)
def s1(A): g=np.zeros((len(A),)+G.M5.shape,np.float32); g.reshape(len(A),-1)[:,G.CELLS]=A; return (ndimage.gaussian_filter(g,(0,3,3))/w0).reshape(len(A),-1)[:,G.CELLS]
TSs,HUs=s1(TS),s1(HU); kt=TSs.mean(0)>.12; kh=HUs.mean(0)>.03; print('squares',kt.sum(),kh.sum())
for ln in list(LD)[:3]:
    Z=feats(*LD[ln]); print(' MAP',ln,{wn:('storm paths',test(Z,W,TSs[:,kt],all_,nperm=200),'hurricane paths',test(Z,W,HUs[:,kh],all_,nperm=200)) for wn,W in WT.items()})
# spring severe weather with winter (Dec-Feb) signals re-matched, by region
def feats2():
    F=np.array([[np.mean([d[k] for k in((y-1,12),(y,1),(y,2)) if k in d] or [np.nan]) for d in D.values()] for y in range(1950,2028)]); F[:,2]-=np.array([np.nanmean(F[max(0,i-30):i+1,2]) for i in range(len(F))]); return (F-np.nanmean(F,0))/np.nanstd(F,0)
Zw=feats2(); Zf=feats((9,10,11),-1); z=np.load(O+'monthly_all.npz'); RG={'Plains':(CO<-94)&(CO>-103)&(CL<43.5),'Southeast':(CO>=-94)&(CL<36.5),'Midwest':(CO>=-94)&(CL>=36.5)&(CO<-80.5),'whole US':np.ones(G.NC,bool)}
for k in('torn','torn_ef2plus','hail','wind'):
    A=z[k][:76]; ok=np.ones(76,bool); ok[:5]=k in('torn','torn_ef2plus'); print(k,'Mar-Jun',{rn:{'fall match':test(Zf,[2,1,1,.5],A[:,2:6][:,:,m].sum((1,2)),ok),'winter match':test(Zw,[2,1,1,.5],A[:,2:6][:,:,m].sum((1,2)),ok),'winter El Nino only':test(Zw,[1,0,0,0],A[:,2:6][:,:,m].sum((1,2)),ok)} for rn,m in RG.items()})
np.savez_compressed(O+'hurr_paths.npz',TS=TS.astype(np.uint8),HU=HU.astype(np.uint8))

# ---- next cell ----

def test2(Z,W,v,ok,N=10,gap=0,mode='mean',timeonly=False,sh=.5,nperm=1000):
    """mode 'line': usual = straight line through the 17 years either side (follows reporting growth); gap: analogs must be more than this many years away; timeonly: placebo that just picks the nearest years"""
    W=np.array(W,float); n=len(v); t=np.arange(n); ok=ok&np.isfinite(Z[:n][:,W>0]).all(1); P=[];Y=[]; fl=.1*v[ok].mean()
    def near(x,ex):
        j=np.array([a for a in range(max(0,x-17),min(n,x+18)) if ok[a] and a not in ex]); 
        if mode=='mean': return max(v[j].mean(),fl)
        b,a=np.polyfit(j-x,v[j],1); return max(a,fl)
    for i in np.flatnonzero(ok):
        c=np.flatnonzero(ok&(np.abs(t-i)>gap)); dd=np.abs(t[c]-i).astype(float) if timeonly else np.sqrt((W*(Z[c]-Z[i])**2)[:,W>0].sum(1)); q=np.argsort(dd)[:N]; w=np.exp(-dd[q]/dd[q].mean()); ex={i,*c[q]}
        P.append(np.average([min(v[j]/near(j,ex),4) for j in c[q]],weights=w)); Y.append(min(v[i]/near(i,ex),4))
    P,Y=np.array(P),np.array(Y); r=np.corrcoef(P,Y)[0,1]
    ch=np.mean([np.corrcoef(np.roll(P,s),Y)[0,1]<r for s in range(6,len(P)-5)])      # chance test that keeps runs of similar years together
    return f'{r:+.2f} ({ch:.0%}, {-100*(1-((1+sh*(P-1)-Y)**2).sum()/((1-Y)**2).sum()):+.0f}%)'
CASES=[('as tested',{}),('placebo: just nearest years',dict(timeonly=True)),('line',dict(mode='line')),('line + analogs 8+ yrs away',dict(mode='line',gap=7))]
A4=[2,1,1,.5]; okA=np.ones(76,bool); okB=okA.copy(); okB[:5]=False
print('SEVERE, fall match, whole-US storm days')
for k in('wind','hail','torn','torn_ef2plus'):
    for mn,ms in(('Jan-Feb',[0,1]),('Mar-Jun',[2,3,4,5]),('Jun-Aug',[5,6,7])):
        v=z[k][:76][:,ms].sum((1,2)); print(' ',k,mn,{n:test2(Zf,A4,v,okB if k in('wind','hail') else okA,**kw) for n,kw in CASES})
print('RAIN/TEMP spring, example region Southwest+S Plains'); m=(CL<36)&(CO<-95)
for k in('prcp','tmax'): v=z[k][:76][:,2:5][:,:,m].mean((1,2)); print(' ',k,{n:test2(Zf,A4,v,okA,**kw) for n,kw in CASES})
print('HURRICANES')
for ln,wn in(('fall before (Sep-Nov)','all four'),('fall before (Sep-Nov)','El Nino only'),('spring (Mar-May)','El Nino+Atlantic'),('early summer (Jun-Jul)','El Nino+Atlantic')):
    Z=feats(*LD[ln])
    for k in('named storms','hurricanes','major hurricanes','ACE','US hurricane landfalls'): print(' ',ln,wn,k,{n:test2(Z,WT[wn],C[k],okA,**kw) for n,kw in CASES})

# ---- next cell ----
import json
# ---- 1. season list, with Mexican landfalls near the border left out ----
ST=[]; cur=None
for l in L:
    if re.match(r'[A-Z]{2}\d{6},',l): cur=None; 
    if re.match(r'AL\d{6},',l): y=int(l[4:8]); cur=dict(y=y,name=l.split(',')[1].strip().title(),w=0,ace=0,us=False,p=[]) if 1950<=y<=2025 else None; (ST.append(cur) if cur else None); continue
    if cur is None or len(l)<40: continue
    p=[x.strip() for x in l.split(',')]; la=float(p[4][:-1]); lo=-float(p[5][:-1]) if p[5][-1]=='W' else float(p[5][:-1]); w=float(p[6]); tr=p[3] in('HU','TS','SS')
    if tr: cur['w']=max(cur['w'],w)
    if tr and w>=34 and p[1] in('0000','0600','1200','1800'): cur['ace']+=w*w/1e4
    if p[2]=='L' and p[3]=='HU' and 24.4<la<=47 and lo>-97.7 and lo<=-66.9 and not(la<25.96 and lo<-96.5) and not(la<27.8 and lo>-79.6): cur['us']=True
    if p[1] in('0000','0600','1200','1800') and(tr or cur['p']): cur['p'].append((la,lo,w if tr else 0))
HAND={(1976,'Belle'),(1977,'Babe'),(1979,'Bob'),(1979,'David'),(1979,'Frederic'),(1980,'Allen')}
for s in ST: s['us']=s['us'] or (s['y'],s['name']) in HAND
KS=['named','hurr','major','us']; Q={k:np.zeros(76) for k in KS}
for s in ST: i=s['y']-1950; Q['named'][i]+=s['w']>=34; Q['hurr'][i]+=s['w']>=64; Q['major'][i]+=s['w']>=96; Q['us'][i]+=s['us']
print('US hits',{y:[s['name'] for s in ST if s['y']==y and s['us']] for y in(1983,1998,2003,2004,2005,2016,2018,2020,2021,2022,2023,2024,2025)},'total',Q['us'].sum(),'1991-2020',{k:v[41:71].mean().round(1) for k,v in Q.items()})
# ---- 2. honest test as it would run live: usual = previous 20 seasons, analogs can't be within 7 years, number = usual x (1 + half the analog lean) ----
USE={'fall':('fall before (Sep-Nov)',[1,0,0,0]),'spring':('spring (Mar-May)',[1,0,1,0]),'summer':('early summer (Jun-Jul)',[1,0,1,0])}; SK={}
for st,(ln,W) in USE.items():
    Z=feats(*LD[ln]); W=np.array(W,float); SK[st]={}
    for k in KS:
        v=Q[k]; P=[];Y=[];B=[]
        for i in range(20,76):
            c=np.flatnonzero((np.abs(np.arange(76)-i)>7)&np.isfinite(Z[:76][:,W>0]).all(1)); dd=np.sqrt((W*(Z[c]-Z[i])**2)[:,W>0].sum(1)); q=np.argsort(dd)[:10]; w=np.exp(-dd[q]/dd[q].mean()); ex={i,*c[q]}
            near=lambda x:max(np.mean([v[j] for j in range(max(0,x-17),min(76,x+18)) if j not in ex]),.1*v.mean()); P.append(np.average([min(v[j]/near(j),4) for j in c[q]],weights=w)); B.append(v[i-20:i].mean()); Y.append(v[i])
        P,Y,B=map(np.array,(P,Y,B)); f=B*(1+.5*(P-1)); e0,e1=np.abs(B-Y),np.abs(f-Y); m0,m1=((B-Y)**2).sum(),((f-Y)**2).sum(); bt=np.mean([((f-Y)**2)[j].sum()<((B-Y)**2)[j].sum() for j in(rg.integers(0,len(Y),len(Y)) for _ in range(2000))]); lo,hi=np.percentile(Y-f,[10,90]); hit=((f>B)==(Y>B)).mean(); r=np.corrcoef(P,Y/np.maximum(B,.1))[0,1]
        SK[st][k]=dict(r=round(float(r),2),miss0=round(float(e0.mean()),2),miss=round(float(e1.mean()),2),err=round(float(100*(m1/m0-1)),1),better=round(float(bt),2),side=round(float(hit),2),lo=round(float(lo),1),hi=round(float(hi),1)); print(st,k,SK[st][k])
# above/below normal call: seasons called busier vs quieter
# ---- 3. corrected ratings and maps for the other types: usual follows a straight line through the years, analogs 8+ years away in the test ----
W=np.array(A4); 
def pickx(i,gap): c=np.array([j for j in range(76) if abs(j-i)>gap and np.isfinite(Zf2[j]).all()]); dd=np.sqrt((W*(Zf2[c]-Zf2[i])**2).sum(1)); o=np.argsort(dd)[:10]; return c[o],dd[o]
F=np.array([[np.mean([dd_[y,m] for m in(9,10,11) if (y,m) in dd_] or [np.nan]) for dd_ in D.values()] for y in range(1950,2027)]); F[:,2]-=np.array([np.nanmean(F[max(0,i-30):i+1,2]) for i in range(77)]); Zf2=(F-np.nanmean(F,0))/np.nanstd(F,0)
def line(A,x,ban,okm,fl):      # usual at year x from a straight line through the years around it
    j=np.array([v for v in range(max(0,x-17),min(77,x+18)) if v not in ban and okm[v]]); t=(j-x).astype(np.float32); a=A[j]; tm=t.mean(); b=((t-tm)[(slice(None),)+(None,)*(a.ndim-1)]*a).sum(0)/((t-tm)**2).sum(); u=a.mean(0)-b*tm; return u if fl is None else np.maximum(u,fl)
SE={'Jan-Feb':(0,1),'Mar-May':(2,3,4),'Jun-Aug':(5,6,7),'Sep-Nov':(8,9,10),'Dec':(11,)}; c,d_=pickx(76,0); w76=np.exp(-d_/d_.mean()); w76/=w76.sum(); TR={}; OUT={}; print([int(YS[j]) for j in c])
for k,src in NMK.items():
    A=sm(z[src]); 
    if src in('torn','torn_ef2plus','hail','wind'): A[76]=np.nan
    if src in('hail','wind'): A[:5]=np.nan
    full=np.isfinite(A).all((1,2)); T_=src in TP; P=[];Y=[]; fl=None if T_ else np.maximum(.25*np.nanmean(A,0),.5 if src=='prcp' else .15)
    for i in range(15,76):
        cc,dd=pickx(i,7); t=i+1; ban={t,*[int(j)+1 for j in cc]}; ww=np.exp(-dd/dd.mean())
        if not full[t]: continue
        an=lambda x:(A[x]-line(A,x,ban,full,fl)) if T_ else np.clip(A[x]/line(A,x,ban,full,fl)-1,-1,3)
        ok=[(wi,an(int(j)+1)) for wi,j in zip(ww,cc) if full[int(j)+1]]; s=sum(x for x,_ in ok); P.append(sum(x*y for x,y in ok)/s); Y.append(an(t))
    P=np.array(P,np.float32);Y=np.array(Y,np.float32); TR[k]={}
    for s,m in SE.items(): m=list(m); r=float(cor(P,Y,m)); ch=float(np.mean([cor(np.roll(P,q,0),Y,m)<r for q in range(6,len(P)-5)])); gn=float(gain(P,Y,m,.4)); TR[k][s]=(round(r,2),round(ch,2),round(gn,1),'some' if r>=.13 and ch>=.95 and gn>.5 else 'slight' if r>=.07 and ch>=.95 and gn>=0 else 'none')
    print(k,TR[k],flush=True); use=[(wi,int(j)+1) for wi,j in zip(w76,c) if full[int(j)+1]]; W_=np.array([x for x,_ in use]); W_/=W_.sum(); ban={x for _,x in use}; OUT[k]={}; av=[];up=[];bs=[]
    for _,x in use: b=line(A,x,ban,full,None if T_ else np.maximum(.25*np.nanmean(A,0),MN[src])); bs.append(b); av.append(A[x]-b if T_ else np.clip(A[x]/b-1,-1,3)); up.append(A[x]>b)
    a_=np.tensordot(W_,np.array(av),1); u_=np.sum(up,0); rare=np.zeros(a_.shape,bool) if T_ else np.mean(bs,0)<=MN[src]*1.0001; assert np.isfinite(a_).all()
    for m in range(12): OUT[k][m+1]=[b64(np.where(rare[m],255,np.clip(a_[m]*10+120,0,250) if T_ else np.clip((1+a_[m])*50,0,250))),b64(u_[m])]
SEA=lambda m:[s for s,v in SE.items() if m in v][0]
J={'year':2027,'fall':2026,'years':[[int(YS[j]),round(100*float(x))] for j,x in zip(c,w76)],'n':NY,'trust':{k:{str(m+1):TR[k][SEA(m)][3] for m in range(12)} for k in NMK},'layers':OUT}
json.dump(J,open(O+'analog2.json','w'),separators=(',',':'))
# history file for the live hurricane match
tk=lambda p:[[round(a*10),round(b*10),int(ww)] for n,(a,b,ww) in enumerate(p) if (n%2==0 or n==len(p)-1)]
H={'seasons':{str(1950+i):[int(Q[k][i]) for k in KS] for i in range(76)},'storms':{str(y):[[s['name'],int(s['w']),int(s['us']),tk(s['p'])] for s in ST if s['y']==y and s['w']>=34] for y in range(1950,2026)},'skill':SK,'nino':{f'{y}-{m}':round(v,2) for (y,m),v in DR['El Nino'].items() if y>=1949},'atl':{f'{y}-{m}':round(v,2) for (y,m),v in DR['Atlantic'].items() if y>=1915}}
s=json.dumps(H,separators=(',',':')); open(O+'hurr_hist.json','w').write(s); print(len(s)/1e6,'MB')

# ---- next cell ----
TR={}
for k,src in NMK.items():
    A=sm(z[src])
    if src in('torn','torn_ef2plus','hail','wind'): A[76]=np.nan
    if src in('hail','wind'): A[:5]=np.nan
    full=np.isfinite(A).all((1,2)); T_=src in TP; P=[];Y=[]; mean=np.nanmean(A,0); fl=None if T_ else np.maximum(.25*mean,.5 if src=='prcp' else .15); use_=np.ones(mean.shape,bool) if T_ or src=='prcp' else mean>=MN[src]*2
    for i in range(15,76):
        cc,dd=pickx(i,7); t=i+1; ban={t,*[int(j)+1 for j in cc]}; ww=np.exp(-dd/dd.mean())
        if not full[t]: continue
        an=lambda x:(A[x]-line(A,x,ban,full,fl)) if T_ else np.clip(A[x]/line(A,x,ban,full,fl)-1,-1,3)
        ok=[(wi,an(int(j)+1)) for wi,j in zip(ww,cc) if full[int(j)+1]]; s=sum(x for x,_ in ok); P.append(sum(x*y for x,y in ok)/s); Y.append(an(t))
    P=np.array(P,np.float32);Y=np.array(Y,np.float32); P-=P.mean(0); Y-=Y.mean(0); P[:,~use_]=np.nan; Y[:,~use_]=np.nan; TR[k]={}
    for s,m in SE.items():
        m=list(m)
        if not use_[m].any(): TR[k][s]=(0,0,0,'none'); continue
        r=float(cor(P,Y,m)); ch=float(np.mean([cor(np.roll(P,q,0),Y,m)<r for q in range(6,len(P)-5)])); gn=float(gain(P,Y,m,.4)); TR[k][s]=(round(r,2),round(ch,2),round(gn,1),'some' if r>=.13 and ch>=.95 and gn>.5 else 'slight' if r>=.07 and ch>=.95 and gn>=0 else 'none')
    print(k,TR[k],flush=True)
J['trust']={k:{str(m+1):TR[k][SEA(m)][3] for m in range(12)} for k in NMK}; json.dump(J,open(O+'analog2.json','w'),separators=(',',':'))
v_=lambda k,m:np.frombuffer(base64.b64decode(OUT[k][m][0]),np.uint8).astype(float)
for k in NMK:
    for m in(1,4): v=v_(k,m); g=v[v<255]; t=k in TP; print(k,m,'spread',((np.percentile(g,[1,10,50,90,99])-120)/10 if t else np.percentile(g,[1,10,50,90,99])*2).round(1),'rare',int((v==255).sum()))

# ---- next cell ----
MN2={'torn':.04,'torn_ef2plus':.015,'hail':.08,'wind':.15,'prcp':.1}
for k,src in NMK.items():
    if src in TP: continue
    A=sm(z[src])
    if src!='prcp': A[76]=np.nan
    if src in('hail','wind'): A[:5]=np.nan
    full=np.isfinite(A).all((1,2)); mean=np.nanmean(A,0); use=[(wi,int(j)+1) for wi,j in zip(w76,c) if full[int(j)+1]]; ban={x for _,x in use}; B=[line(A,x,ban,full,.1*mean) for _,x in use]; num=sum(wi*A[x] for wi,x in use); den=sum(wi*b for (wi,_),b in zip(use,B)); u_=np.sum([A[x]>b for (_,x),b in zip(use,B)],0); q=num/np.maximum(den,1e-6); rare=den/sum(wi for wi,_ in use)<MN2[src]
    for m in range(12): OUT[k][m+1]=[b64(np.where(rare[m],255,np.clip(q[m]*50,0,250))),b64(u_[m])]
    for m in(0,3): g=100*q[m][~rare[m]]; print(k,m+1,'spread',np.percentile(g,[1,10,50,90,99]).round(),'rare',int(rare[m].sum()),'US total as % of usual',round(float(100*num[m].sum()/den[m].sum())))
for k in('torn','torn_ef2plus','hail','wind'): TR[k]={s:(*v[:3],'none') for s,v in TR[k].items()}      # also failed when scored on nationwide totals
J['trust']={k:{str(m+1):TR[k][SEA(m)][3] for m in range(12)} for k in NMK}; J['layers']=OUT; json.dump(J,open(O+'analog2.json','w'),separators=(',',':')); print(J['trust'])