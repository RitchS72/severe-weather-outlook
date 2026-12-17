# Hurricane seasons after the years most like this one -> hurr_analog.json (Looking Ahead, Analog years). History and test scores are in hurr_hist.json.
# Match: fall (Sep-Nov) El Nino until spring readings are in; then Mar-May, later Jun-Jul, El Nino + Atlantic water temperature.
import json, requests, numpy as np, datetime as dt
GD='/home/claude/grid/'; H=json.load(open(GD+'hurr_hist.json'))
sp=lambda d:{tuple(map(int,k.split('-'))):v for k,v in d.items()}
N,A=sp(H['nino']),sp(H['atl'])
try:
    for l in requests.get('https://www.cpc.ncep.noaa.gov/data/indices/detrend.nino34.ascii.txt',timeout=60).text.split('\n')[1:]:
        q=l.split()
        if len(q)==5: N[int(q[0]),int(q[1])]=float(q[4])
except Exception as e: print('hurr_analog: El Nino reading not updated',type(e).__name__)
try:
    for l in requests.get('https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/v6/index/ersst.v6.amo.dat',timeout=60).text.split('\n'):
        q=l.split()
        if len(q)==3 and q[0].isdigit() and abs(float(q[2]))<9: A[int(q[0]),int(q[1])]=float(q[2])
except Exception as e: print('hurr_analog: Atlantic reading not updated',type(e).__name__)
KS=['named','hurr','major','us']; YH=sorted(map(int,H['seasons'])); V=np.array([H['seasons'][str(y)] for y in YH],float)
def run(today):
    T=today.year+(today.month==12); has=lambda d,ms,y:all((y,m) in d for m in ms)      # season being looked at
    if today.month<12 and has(N,(6,7),T) and has(A,(6,7),T) : st,ms,off,W='summer',(6,7),0,(1,1)
    elif today.month<12 and has(N,(3,4,5),T) and has(A,(3,4,5),T): st,ms,off,W='spring',(3,4,5),0,(1,1)
    else: st,ms,off,W='fall',(9,10,11),-1,(1,0)
    while not has(N,ms,T+off):      # early December, before November is posted
        ms=ms[:-1]
        if not ms: return None
    m_=lambda d,y:np.mean([d[y+off,m] for m in ms]) if has(d,ms,y+off) else np.nan
    ys=list(range(YH[0],T+1)); F=np.array([[m_(N,y),m_(A,y)] for y in ys]); F[:,1]-=np.array([np.nanmean(F[max(0,i-30):i+1,1]) for i in range(len(F))]); Z=(F-np.nanmean(F,0))/np.nanstd(F,0)
    W=np.array(W,float); i=T-YH[0]; c=np.array([j for j in range(len(YH)) if YH[j]<T and np.isfinite(Z[j][W>0]).all()]); d=np.sqrt((W*(Z[c]-Z[i])**2)[:,W>0].sum(1)); o=np.argsort(d)[:10]; q=c[o]; w=np.exp(-d[o]/max(d[o].mean(),1e-6)); n=len(YH); out={'season':T,'stage':st,'years':[YH[j] for j in q],'est':{}}
    for k,key in enumerate(KS):
        v=V[:,k]; near=lambda x:max(np.mean([v[j] for j in range(max(0,x-17),min(n,x+18)) if j not in set(q)]),.1*v.mean())
        P=np.average([min(v[j]/near(j),4) for j in q],weights=w); B=v[-20:].mean(); s=H['skill'][st][key]; tr='some' if s['better']>=.95 else 'slight' if s['better']>=.75 else 'none'; f=B*(1+.5*(P-1)) if tr!='none' else B
        out['est'][key]=[round(float(f),1),round(max(0,float(f+s['lo'])),1),round(float(f+s['hi']),1),round(float(B),1),tr]
    out['seasons']={str(YH[j]):[int(x) for x in V[j]] for j in q}; out['storms']={str(YH[j]):H['storms'][str(YH[j])] for j in q}; return out
if __name__=='__main__':
    o=run(dt.date.today())
    if o: json.dump(o,open(GD+'hurr_analog.json','w'),separators=(',',':')); print('hurr_analog',o['season'],o['stage'],o['years'],o['est'])
