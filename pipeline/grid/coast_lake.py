# Nor'easters and lake-effect snow for the next 8 days, from 6 GEFS members (control + 1-5). Writes coast_lake.npz.
# Nor'easter = chance of damaging reports (heavy snow, ice storm, blizzard, high wind, coastal flood) within 25 miles on a day with a low that fits the
# East Coast winter storm rules of Hirsch et al. (2001). Lake-effect = chance of a lake-effect snow report within 25 miles.
# Learned from 671 forecasts, Oct 2020 - Aug 2026, and tested on seasons left out. Made again only when a new GEFS run is in. October to April only.
import sys,os,csv,io,datetime as dt,numpy as np,eccodes
for d in('gefs','grid'): sys.path.insert(0,f'/home/claude/{d}')
import gridfeat as G,gefsfeat as g
from concurrent.futures import ThreadPoolExecutor
GD='/home/claude/grid/'; OUT=GD+'coast_lake.npz'; MEM=['c00']+[f'p{i:02d}' for i in range(1,6)]; ST=list(range(6,205,6)); E_=(52,24,-93,-55)
V={('PRMSL','mean sea level'):'p',('UGRD','10 m above ground'):'u',('VGRD','10 m above ground'):'v',('APCP','surface'):'a',('TMP','2 m above ground'):'t',('TMP','850 mb'):'T8',('UGRD','850 mb'):'U8',('VGRD','850 mb'):'V8',('RH','850 mb'):'R8',('TMP','700 mb'):'T7'}
def pull(day):
    r0=int((90-E_[0])*2); r1=int((90-E_[1])*2)+1; c0=int((E_[2]+360)*2); c1=int((E_[3]+360)*2)+1
    def job(a):
        m,f=a; b=f'{g.LIVE}/gefs.{day:%Y%m%d}/00/atmos/pgrb2ap5/ge{m}.t00z.pgrb2a.0p50.f{f:03d}'; t=g.get(b+'.idx'); o={}
        if t is None: return a,o
        for v,l,desc,s,e in g.parse_idx(t.decode()):
            k=V.get((v,l))
            if k and k not in o:
                h=eccodes.codes_new_from_message(g.get(b,(s,e if e is not None else ''))); o[k]=eccodes.codes_get_values(h).reshape(eccodes.codes_get(h,'Nj'),eccodes.codes_get(h,'Ni'))[r0:r1,c0:c1].astype(np.float32); eccodes.codes_release(h)
        return a,o
    with ThreadPoolExecutor(12) as ex: R=dict(ex.map(job,[(m,f) for m in MEM for f in ST]))
    if any(len(R[m,f])<len(V) for m in MEM for f in ST): raise RuntimeError('GEFS run not complete')
    W={k:np.stack([[R[m,f][k][::2,::2] for f in ST] for m in MEM]) for k in'puv'}; W['p']=W['p']/100
    W.update({k:np.stack([[R[m,f][k][6:23:2,0:39:2] for f in ST] for m in MEM]) for k in('T8','U8','V8','R8','T7')}); D=np.zeros((len(MEM),8,3,57,77),np.float32)
    for i,m in enumerate(MEM):
        for L in range(8): s=[24*L+18,24*L+24,24*L+30,24*L+36]; a=np.stack([R[m,f]['a'] for f in s]); t=np.stack([R[m,f]['t'] for f in s]); D[i,L]=a.sum(0),(a*(t<273.65)).sum(0),t.mean(0)-273.15
    W['d']=D; return W
def water(day):
    """Great Lakes surface temperatures from NOAA GLERL; the 2011-2026 median for the date if the files can't be read"""
    import requests; o=[]; n=np.load(GD+'lake_norm.npy')
    for i,k in enumerate('smhoe'):
        v=None
        try:
            R=list(csv.reader(io.StringIO(requests.get(f'https://apps.glerl.noaa.gov/coastwatch/webdata/statistic/csv/all_year_glsea_avg_{k}_C.csv',timeout=40).text))); T={int(r[0]):r for r in R[1:] if r and r[0].isdigit()}
            for b in range(15):
                d=day-dt.timedelta(b); c=R[0].index(str(d.year))
                try: v=float(T[d.timetuple().tm_yday][c]); break
                except (ValueError,KeyError,IndexError): pass
            if v is not None and not -2<v<32: v=None
        except Exception as e: print('lake',k,repr(e)[:80])
        o.append(float(n[i,day.timetuple().tm_yday-1]) if v is None else v)
    return o
lg=lambda p:np.log(np.clip(p,1e-5,1-1e-5)/(1-np.clip(p,1e-5,1-1e-5))); sg=lambda x:1/(1+np.exp(-x))
def nor_odds(M,X,day):
    import norfeat as N; O=np.zeros((8,G.NC),np.float32); n=len(N.NEC)
    for L in range(8):
        a=2*np.pi*(day+dt.timedelta(L)).timetuple().tm_yday/365.25; x=np.column_stack([X[L],np.full(n,np.sin(a)),np.full(n,np.cos(a)),N.CL[N.NEC],N.CO[N.NEC],np.full(n,L)]).astype(np.float32)
        f,w,p,c=x[:,0],x[:,3],x[:,5],x[:,6]; l=np.column_stack([x,f*p,f*c,f*w,x[:,1]*w,x[:,1]*c,x[:,1]*p,np.maximum(w-12,0),c*w/10,f*x[:,4]/10]); O[L,N.NEC]=sg((lg(M['logit'].predict_proba(l)[:,1])+lg(M['trees'].predict_proba(x)[:,1]))/2)
    return O
def lake_odds(M,X,day,cells):
    import lakefeat as K; H=np.load(GD+'lake_clim.npz')['clim'].astype(float); k=M['keep']; O=np.zeros((8,G.NC),np.float32); n=len(cells)
    for L in range(8):
        q=(day+dt.timedelta(L)).timetuple().tm_yday; a=2*np.pi*q/365.25; x=np.column_stack([X[L],np.full(n,np.sin(a)),np.full(n,np.cos(a)),K.CL[cells],K.CO[cells],np.full(n,L),lg(H[q-1]+1e-4)])[k].astype(np.float32)
        l=np.column_stack([np.minimum(x,[99]*24),np.sqrt(np.clip(x[:,0],0,None)),np.sqrt(np.clip(x[:,2],0,None)),np.sqrt(np.clip(x[:,0],0,None))*x[:,11],np.clip(-x[:,7]-8,0,10)*(x[:,4]>0),x[:,11]*x[:,12]])
        p=sg((lg(M['logit'].predict_proba(l)[:,1])+lg(M['trees'].predict_proba(x)[:,1]))/2); O[L,cells[k]]=np.where(p>.4,.4+.15*(p-.4),p)      # odds above 40% came true about 42% of the time in testing
    return O
def main(day=None):
    import joblib,norfeat as N,lakefeat as K
    day=day or dt.date.fromisoformat(str(np.load(GD+'pred_gefs.npz',allow_pickle=True)['run']))
    if day.month not in(10,11,12,1,2,3,4):
        if os.path.exists(OUT): os.remove(OUT)
        print('coast and lakes: off season'); return
    if os.path.exists(OUT) and str(np.load(OUT,allow_pickle=True)['run'])==str(day): print('coast and lakes: already made for',day); return
    W=pull(day); Xn,flag,trk=N.feats(W['p'],W['u'],W['v'],W['d']); Z=K.load(GD+'lake_fetch.npz'); T=water(day); Xl=K.feats(*(W[k] for k in('T8','U8','V8','R8','T7')),W['d'],T,Z)
    n=nor_odds(joblib.load(GD+'nor_model.pkl'),Xn,day); l=lake_odds(joblib.load(GD+'lake_model.pkl'),Xl,day,Z[0]); np.savez(OUT,run=str(day),nor=n,lake=l,count=flag.sum(1).astype(int),water=np.array(T))
    print('nor\'easter odds',day,'highest by day',[f'{100*v:.0f}%' for v in n.max(1)],'members with one',flag.sum(1).astype(int).tolist()); print('lake-effect odds highest by day',[f'{100*v:.0f}%' for v in l.max(1)],'water C',np.round(T,1))
if __name__=='__main__': main(dt.date.fromisoformat(sys.argv[1]) if len(sys.argv)>1 else None)
