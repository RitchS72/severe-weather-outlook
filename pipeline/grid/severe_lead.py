# Tornado, hail and wind outlook for every one of the next 12 months -> severe_lead_out.npz: each square's odds against the usual, w_ = 1 where the lean passed testing, and prev_ = the same made one month earlier.
# Drivers (last 3 months): 13 ocean areas from NOAA ERSST v5 (El Nino region, Gulf, Caribbean, Gulf Stream, tropical and north Atlantic, Pacific areas, Indian Ocean) and the live pressure / jet stream patterns
# from CPC (WP = the North Pacific Oscillation aloft, EA, EP-NP, PNA, NAO, AO). Two ridge models (El Nino + Gulf; all 19 drivers) are averaged, half by region and half nationwide, and half of the lean is used for the 14 month and type pairs that beat
# the average (+1.4% together, 1990-2025, no hindsight, up to 6 months ahead). Every other month gets a light lean, 20% of it (December 10%): in the same test those came out about even with the average (+0.06%).
import sys, re, time, requests, numpy as np, datetime as dt
GD='/home/claude/grid/'; sys.path.insert(0,GD); import gridfeat as G
Z=np.load(GD+'severe_lead.npz'); BX=[str(x) for x in Z['boxes']]; KS=['torn','torn_ef2plus','hail','wind']; OC=['Nino34','Gulf','Caribbean','Gulf Stream','Trop N Atl','N Atl cool spot','NE Pacific','SoCal-Baja','NW Pacific','Warm pool','Indian']
PASS={'torn':(2,3,6,7,10),'torn_ef2plus':(2,3,4,5,7,10),'hail':(10,),'wind':(2,3)}; MAXL=6      # months (1-12) that beat the average 1990-2025 with no hindsight, up to 6 months ahead
def get(u):
    for i in range(3):
        try:
            q=requests.get(u,timeout=90)
            if q.ok: return q
            if q.status_code==404: return None
        except Exception: pass
        time.sleep(3)
def oceans(today):
    raw=Z['raw'].astype(np.float64); wb=Z['wb'].reshape(len(Z['wb']),-1); jl=Z['jl']
    while True:
        y,m=1920+len(raw)//12,len(raw)%12+1
        if (y,m)>=(today.year,today.month): break
        q=get(f'https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/netcdf/ersst.v5.{y}{m:02d}.nc')
        if q is None: break
        import netCDF4
        d=netCDF4.Dataset('s.nc',memory=q.content); a=np.ma.filled(d['sst'][:].astype(np.float32),np.nan).squeeze(); a=a[np.argsort(-np.array(d['lat'][:]))]; raw=np.vstack([raw,(wb@np.nan_to_num(np.where(a<-5,np.nan,a)[jl]).ravel())[None]])
    A=np.full_like(raw,np.nan)
    for m in range(12):
        ix=np.arange(m,len(raw),12)
        for a in range(30,len(ix)): A[ix[a]]=raw[ix[a]]-raw[ix[a-30:a]].mean(0)
    A=(A[:,:-1]-A[:,-1:])[360:]; c=lambda n:A[:,BX.index(n)]; return np.stack([c(n) for n in OC]+[c('Nino12')-c('Nino4'),c('PMM')],1)
def patterns():
    T=Z['tele'].astype(np.float64); T=T[:np.flatnonzero(np.isfinite(T).all(1))[-1]+1]; new={}
    q=get('https://ftp.cpc.ncep.noaa.gov/wd52dg/data/indices/tele_index.nh'); a=get('https://www.cpc.ncep.noaa.gov/products/precip/CWlink/daily_ao_index/monthly.ao.index.b50.current.ascii'); ao={}
    for l in (a.text if a else '').split('\n'):
        p=l.split()
        if len(p)==3 and p[0].isdigit(): ao[(int(p[0])-1950)*12+int(p[1])-1]=float(p[2])
    for l in (q.text if q else '').split('\n'):
        if re.match(r'^(19|20)\d\d\s+\d+\s',l):
            v=[float(x) for x in re.findall(r'-?\d+\.\d+',l)]; t=(int(l[:4])-1950)*12+int(l.split()[1])-1
            if t in ao: new[t]=[0. if v[i]<-90 else v[i] for i in(2,1,3,4,0)]+[ao[t]]
    for t in range(len(T),len(T)+24):
        if t not in new: break
        T=np.vstack([T,new[t]])
    return T
def logdep(v,y0=0,k0=.15):      # log ratio to a straight line through the 15 years either side
    o=np.full(len(v),np.nan); fl=max(k0*np.nanmean(v[y0:]),.5)
    for y in range(y0,len(v)):
        j=np.array([q for q in range(max(y0,y-15),min(len(v),y+16)) if q!=y and np.isfinite(v[q])]); b=np.polyval(np.polyfit(j-y,v[j],1),0); o[y]=np.log((v[y]+fl)/(max(b,0)+fl))
    return o
def lean(X,k,y,m,L):      # y = years since 1950, m = 0-11; returns log lean by region and nationwide
    C=Z['counts'][KS.index(k)].astype(np.float64); C=np.concatenate([C,C.sum(0)[None]]); ny=min(C.shape[1],y); y0=5 if k in('hail','wind') else 0
    z=np.stack([X[t-2:t+1].mean(0) if (t:=q*12+m-L)>=2 else np.full(X.shape[1],np.nan) for q in list(range(ny))+[y]]); tr=np.array([q for q in range(y0,ny) if np.isfinite(z[q]).all()]); H=[]
    for cols,lam in(([0,11,1],20.),(list(range(X.shape[1])),150.)):
        mu,sd=z[tr][:,cols].mean(0),z[tr][:,cols].std(0)+1e-9; a=(z[tr][:,cols]-mu)/sd; H.append(((z[-1][cols]-mu)/sd)@np.linalg.solve(a.T@a+lam*np.eye(len(cols)),a.T))
    s=[]
    for c in C:
        w=np.array([sum(c[q+(u//12),u%12] if 0<=q+(u//12)<ny else np.nan for u in(m-1,m,m+1)) for q in range(ny)])
        if np.nanmean(w[y0:])<6: s.append(np.nan); continue
        ld=logdep(np.where(np.isfinite(w),w,np.nanmean(w[-15:])),y0)[tr]; s.append(float(np.mean([h@(ld-ld.mean()) for h in H])))
    s=np.array(s); return .5*np.nan_to_num(s[:-1])+.5*s[-1],s[-1]
def tomap(v):
    from scipy import ndimage
    r=Z['region']; g=np.zeros(G.M5.shape,np.float32); w=g.copy(); ok=r>=0; a=np.zeros(G.NC,np.float32); a[ok]=v[r[ok]]; g.ravel()[G.CELLS]=a; w.ravel()[G.CELLS]=ok; return (ndimage.gaussian_filter(g,3)/np.maximum(ndimage.gaussian_filter(w,3),.02)).ravel()[G.CELLS]
def build(today,X=None):
    if X is None: O,T=oceans(today),patterns(); n=min(len(O),len(T)); X=np.concatenate([O[:n],T[:n]],1)
    last=len(X)-1; out={}; say={}
    for a in range(0,13):      # 0 = the month under way
        t=(today.year-1950)*12+today.month-1+a; m=t%12; lab=f'{dt.date(1950+t//12,m+1,1):%b%Y}'
        for k in KS:
            for pre,XX in(('',X),('prev_',X[:-1])):
                L=t-len(XX)+1
                if L<1 or (pre and a in(0,12)): continue
                ok=m+1 in PASS[k] and L<=MAXL; w=.5 if ok else .1 if m==11 else .2; v,us=lean(XX,k,t//12,m,L); out[f'{pre}{k}_{lab}']=np.clip(np.exp(w*tomap(v)),.5,1.8).astype(np.float32)
                if not pre: out[f'w_{k}_{lab}']=int(ok); say[f'{k} {lab}'+('*' if ok else '')]=[int(round(100*float(np.exp(w*q)))) for q in list(v)+[us]]
    return last,out,say
if __name__=='__main__':
    last,o,say=build(dt.date.today()); np.savez_compressed(GD+'severe_lead_out.npz',**o); print('severe lead: drivers through',f'{1950+last//12}-{last%12+1:02d}','| % of usual (* = tested lean): S Plains, N Plains, Midwest, Mid-South, Southeast, Northeast, West, US',say)
