# Analog years for Looking Ahead -> analog.json. Finds the 5 past years whose whole-ocean temperature map looks most like this year's:
#   short = latest 3-month average (for the next 4 months), long = latest 12-month average (for the next 13 months). Re-matches by itself when NOAA posts a new month.
# sst4.npz: NOAA ERSST v5 on a 4-degree grid from Jan 1920; analog_months.npz: monthly storm days, rain and temperature 1950-2026; analog_hist.json: hurricane seasons, year facts, test scores.
import json, io, requests, numpy as np, datetime as dt
GD='/home/claude/grid/'; MON=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
z=np.load(GD+'sst4.npz'); USE,W4=z['use'],z['w']; R=z['sst'].astype(np.float32)/100; H=json.load(open(GD+'analog_hist.json'))
def new_month(y,m):
    import netCDF4
    r=requests.get(f'https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/netcdf/ersst.v5.{y}{m:02d}.nc',timeout=60)
    if r.status_code!=200: return None
    d=netCDF4.Dataset('m.nc',memory=r.content); a=np.ma.filled(d['sst'][:].astype(np.float32),np.nan).squeeze(); la=np.array(d['lat'][:]); a=a[np.argsort(-la)]; a=np.where(a<-5,np.nan,a)      # north first, as in sst4
    import warnings; warnings.filterwarnings('ignore'); v=np.nanmean(a[:88].reshape(44,2,90,2),(1,3))[USE]; return np.where(np.isfinite(v),v,R[-12:].mean(0))
def extend():
    global R; t=dt.date.today()
    while True:
        y,m=1920+len(R)//12,len(R)%12+1
        if (y,m)>=(t.year,t.month): return
        try: v=new_month(y,m)
        except Exception as e: print('analog: ocean map not updated',type(e).__name__); return
        if v is None: return
        R=np.vstack([R,v[None]])
def depart(R):      # each month against the same month in the 30 years before, minus the ocean-wide mean
    A=np.full_like(R,np.nan)
    for m in range(12):
        ix=np.arange(m,len(R),12)
        for a in range(30,len(ix)): A[ix[a]]=R[ix[a]]-R[ix[a-30:a]].mean(0)
    return A-(A@W4/W4.sum())[:,None]
def line(A,x,ban,ok,fl):      # the usual for year x: straight line through the 17 years either side
    j=np.array([v for v in range(max(0,x-17),min(len(A),x+18)) if v not in ban and ok[v]]); t=(j-x).astype(np.float32); a=A[j]; tm=t.mean(); b=((t-tm).reshape((-1,)+(1,)*(a.ndim-1))*a).sum(0)/((t-tm)**2).sum(); u=a.mean(0)-b*tm; return u if fl is None else np.maximum(u,fl)
TP=('tmax','tmin'); MN={'torn':.04,'torn_ef2plus':.015,'hail':.08,'wind':.15,'rain_in':.1}; KS=['named','hurr','major','us']
import base64; b64=lambda a:base64.b64encode(np.clip(np.round(a),0,255).astype(np.uint8).tobytes()).decode()
MZ=np.load(GD+'analog_months.npz'); KM=[k for k in MZ.files if k not in('sub','mn','sc')]; DAT={k:np.where(MZ[k]==65535,np.nan,MZ[k]*MZ['sc'][i]+MZ['mn'][i]).astype(np.float32) for i,k in enumerate(KM)}; LASTY=2025      # last complete year in the records
_t=np.load(GD+'torn_tracks.npz'); TOR,TST=_t['t'],[str(x) for x in _t['st']]      # every tornado: year, month, day, start and end (x100), rating, killed, state
def match(D,n,last):      # n-month average ending at month index `last`
    def vec(t): return D[t-n+1:t+1].mean(0)*np.sqrt(W4)
    a=vec(last); y0,e=1920+last//12,last%12+1; o=[]
    for y in range(1950,LASTY):      # the year after the match has to be complete in the records
        b=vec((y-1920)*12+e-1)
        if np.isfinite(b).all(): o.append((float(a@b/np.sqrt((a@a)*(b@b))),y))
    return y0,e,sorted(o,reverse=True)[:5]
def season(D,V,n,nm,w_,last):      # hurricane season estimate from the pattern in the w_ months ending at `last`
    e=last%12+1; e2,l2=(e,last) if e>=11 or e<=7 else (7,last-(e-7)); y2,e2,M2=match(D,w_,l2); S_=y2+(e2>=11); off=int(e2>=11); sy=[y+off for _,y in M2]; w2=np.array([max(s,.02) for s,_ in M2]); q=[y-1950 for y in sy]; est={}
    for j,key in enumerate(KS):
        v=V[:,j]; near=lambda x:max(np.mean([v[i] for i in range(max(0,x-17),min(n,x+18)) if i not in q]),.1*v.mean()); P=np.average([min(v[x]/near(x),4) for x in q],weights=w2); B=v[-20:].mean(); s=H['scores']['hur'][nm][str(e2)][key]; f=B*(1+.5*(P-1)) if s['tr']!='none' else B; est[key]=[round(float(f),1),round(max(0,float(f+s['lo'])),1),round(float(f+s['hi']),1),round(float(B),1),s['tr']]
    return S_,M2,off,sy,est
def build():
    extend(); t0=dt.date.today(); now=min(t0.year*12+t0.month-1,(1920+(len(R)-1)//12)*12+(len(R)-1)%12+1); TK={}; D=depart(R); last=len(R)-1; out={'sub':b64(0*np.zeros(0)),'short':None,'long':None}; V=np.array([H['seasons'][str(y)] for y in range(1950,1950+len(H['seasons']))],float); n=len(V)
    for nm,w_,leads in(('short',3,range(1,5)),('long',12,range(1,14))):
        y0,e,M=match(D,w_,last); yrs=[y for _,y in M]; w=np.array([max(s,.02) for s,_ in M]); st=(last-w_+1)%12; o={'end':f'{y0}-{e:02d}','span':f'{MON[st]}–{MON[e-1]}','years':[[y,round(100*s)] for s,y in M],'layers':{},'nat':{},'trust':{},'yl':{}}
        for k in KM:
            A=DAT[k]; o['layers'][k]={}; o['nat'][k]={}; o['trust'][k]={}; o['yl'][k]={}; T=k in TP
            for l in leads:
                t=e-1+l; dy,m=t//12,t%12; lab=f'{MON[m]}{y0+dy}'
                if (y0+dy)*12+m<=now: continue      # Looking Ahead starts next month
                X=A[:,m]; ok=np.isfinite(X).all(1); xs=[(wi,y+dy-1950,y) for wi,y in zip(w,yrs) if 0<=y+dy-1950<len(X) and ok[y+dy-1950]]
                if len(xs)<3: continue
                ban={x for _,x,_ in xs}; mu=np.nanmean(X,0); B=[line(X,x,ban,ok,None if T else .1*mu) for _,x,_ in xs]; ws=sum(a for a,_,_ in xs)
                if T: v=sum(a*(X[x]-b) for (a,x,_),b in zip(xs,B))/ws; enc=np.clip(v*10+120,0,250)
                else: den=sum(a*b for (a,_,_),b in zip(xs,B)); enc=np.where(den/ws<MN[k],255,np.clip(50*sum(a*X[x] for a,x,_ in xs)/np.maximum(den,1e-6),0,250))
                up=np.sum([X[x]>b for (_,x,_),b in zip(xs,B)],0); o['layers'][k][lab]=[b64(enc),b64(up),len(xs)]; o['trust'][k][lab]=H['scores']['map'][nm][k][str(m+1)]
                # each year by itself: storms as % of the usual, temperature as departure
                o['yl'][k][lab]={str(y):b64(np.clip((X[x]-b)*10+120,0,250) if T else np.where(b<MN[k],255,np.clip(50*X[x]/np.maximum(b,1e-6),0,250))) for (_,x,y),b in zip(xs,B) if k not in('torn','torn_ef2plus')}
                if k=='torn':
                    for _,x,_ in xs:
                        g=TOR[(TOR[:,0]==1950+x)&(TOR[:,1]==m+1)]; TK[f'{1950+x}-{m+1}']=g[:,2:].tolist()
                tot=X.mean(1); nb=[float(line(tot[:,None],x,ban,ok,None)[0]) for _,x,_ in xs]; o['nat'][k][lab]=[[y,round(float(tot[x]-b),1) if T else (round(100*float(tot[x])/b) if b>.004 else None)] for (_,x,y),b in zip(xs,nb)]
        # hurricane season: the next one, matched at the latest month tested for it (through July)
        S_,M2,off,sy,est=season(D,V,n,nm,w_,last)
        o['hur']={'season':S_,'match':[[y,y+off] for _,y in M2],'est':est,'seasons':{str(y):H['seasons'][str(y)] for y in sy}}
        try: p=season(D,V,n,nm,w_,last-1); o['hur']['prev']={k:v[0] for k,v in p[4].items()} if p[0]==S_ else None      # the same estimate made a month earlier
        except Exception: o['hur']['prev']=None
        o['next']=int(e>=9); out[nm]=o
    need={y+out[k]['next'] for k in('short','long') for y,_ in out[k]['years']}|{b for k in('short','long') for _,b in out[k]['hur']['match']}; out['facts']={str(y):H['facts'].get(str(y)) for y in sorted(need)}; out['storms']={str(y):H['storms'][str(y)] for k in('short','long') for _,y in out[k]['hur']['match']}
    out['tracks']=TK; out['tst']=TST; out['sub']=base64.b64encode(MZ['sub'].astype(np.uint16).tobytes()).decode(); return out
if __name__=='__main__':
    o=build(); s=json.dumps(o,separators=(',',':'),ensure_ascii=False); open(GD+'analog.json','w').write(s)
    for k in('short','long'): print('analog',k,o[k]['end'],o[k]['years'],'season',o[k]['hur']['season'],o[k]['hur']['est'])
    print('analog size',round(len(s)/1e6,2),'MB')
