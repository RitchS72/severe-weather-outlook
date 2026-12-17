# Monthly rain and snow outlook for every one of the next 12 months -> long_range.npz: each month's share of the usual amount (rain_, snow_), how it was made (rsrc_),
# whether the lean is a tested one or a light one (w_ = 1 or 0), and what it would have been one month earlier (prev_).
# Rain  tested: Jan Feb Mar Nov Dec El Nino / La Nina effect (half size), Apr May Jul Oct NOAA's seasonal models (NMME, issued around the 8th, 40% size). Other distances and months: a light lean
#       (NOAA models at 20%, or the El Nino effect at 10-30%). In testing on 1951-2026 the light leans came out about even with the average, from -0.1% to +1%.
# Snow  tested: Feb Mar Nov Dec El Nino effect (60% size, Dec 40%). Other months: light (10-30%).
import io, time, requests, numpy as np, datetime as dt
GD='/home/claude/grid/'; C=np.load(GD+'longrange.npz'); G_=None
import sys; sys.path.insert(0,GD); import gridfeat as G
r,c=np.divmod(G.CELLS,G.M5.shape[1]); CL,CO=50-.5*r,(-125+.5*c)%360
RL={10:4,11:5,0:5,1:6,2:5}; SL={10:4,11:5,1:6,2:6}; NL={3:6,4:6,6:4,9:4}      # how many months ahead each has tested well
SW={10:.6,11:.4,1:.6,2:.6}      # size of the tested snow leans
def light_r(m,lag): return .3 if m==10 else .15 if m in(0,1,2,11) or (lag<=6 and m in(3,6)) else .1      # size of the El Nino effect where it is only a light lean
def light_s(m,lag): return .3 if m in(10,1,2) or (m==3 and lag<=6) else .15 if m in(3,9) or (m==11 and lag<=6) else .1
def get(u):
    for i in range(3):
        try:
            q=requests.get(u,timeout=90)
            if q.ok: return q
            if q.status_code==404: return None
        except Exception: pass
        time.sleep(3)
def nino():
    S={}
    for l in get('https://www.cpc.ncep.noaa.gov/data/indices/detrend.nino34.ascii.txt').text.split('\n')[1:]:
        q=l.split()
        if len(q)==5: S[int(q[0])*12+int(q[1])-1]=float(q[4])
    return S
def smooth(v,s=1):
    from scipy import ndimage
    g=np.zeros(G.M5.shape,np.float32); w=g.copy(); g.ravel()[G.CELLS]=v; w.ravel()[G.CELLS]=1; return (ndimage.gaussian_filter(g,s)/np.maximum(ndimage.gaussian_filter(w,s),.05)).ravel()[G.CELLS]
def model(today,skip=0):      # newest NOAA seasonal model blend: (issue month, rain rate departures by month on the app's squares)
    import netCDF4
    for back in(skip,skip+1):
        t=today.year*12+today.month-1-back; y,m=t//12,t%12+1; q=get(f'https://ftp.cpc.ncep.noaa.gov/NMME/realtime_anom/ENSMEAN/{y}{m:02d}0800/NMME.prate.{y}{m:02d}.ENSMEAN.anom.nc')
        if q is None: continue
        d=netCDF4.Dataset('n.nc',memory=q.content); A=np.ma.filled(d['fcst'][:].astype(float),np.nan).squeeze(); la=np.array(d['lat'][:],float); lo=np.array(d['lon'][:],float)
        if la[0]>la[-1]: A=A[:,::-1]; la=la[::-1]
        Y=(CL-la[0])/(la[1]-la[0]); X=(CO-lo[0])/(lo[1]-lo[0]); i=np.floor(Y).astype(int); j=np.floor(X).astype(int); a,b=Y-i,X-j
        return t,A[:,i,j]*(1-a)*(1-b)+A[:,i+1,j]*a*(1-b)+A[:,i,j+1]*(1-a)*b+A[:,i+1,j+1]*a*b
def one(t,x,last,M):      # month t: rain share, source, tested?, snow share, tested?
    m=t%12; lag=t-last; l=min(max(lag,1),14)-1; N=M is not None and 0<=t-M[0]<len(M[1]) and np.isfinite(M[1][t-M[0]]).all() and 1e-9<np.abs(M[1][t-M[0]]).max()<1e-3
    en=lambda q:C[f'{q}{m}'][l].astype(np.float32)*(x-float(C[f'{q}x{m}'][l])); nm=lambda w:w*smooth(M[1][t-M[0]])*C['nm'][m]
    if m in RL and 1<=lag<=RL[m]: d,c,ok=.5*en('r'),'lr_en',1
    elif m in NL and N and t-M[0]<=NL[m]: d,c,ok=nm(.4),'lr_nm',1
    elif m in(3,4,5,6,7,8,9,11) and N: d,c,ok=nm(.1 if m==6 and t-M[0]>6 else .2),'lr_nm',0
    else: d,c,ok=light_r(m,lag)*en('r'),'lr_en',0
    if m in(5,6,7,8): return np.clip(1+d,.4,2.2),c,ok,None,0
    so=m in SL and 1<=lag<=SL[m]; return np.clip(1+d,.4,2.2),c,ok,np.clip(1+(SW[m] if so else light_s(m,lag))*en('s'),.5,1.6)**2,int(so)
def build(today,S=None,M=None,M0=None):
    live=S is None; S=S or nino(); last=max(S); rd=lambda q:float(np.clip(np.mean([S[q-k] for k in range(3)]),-2.5,2.5)); out={}
    if live:
        M=model(today)
        try: M0=model(today,today.year*12+today.month-M[0]) if M else None
        except Exception: M0=None
    for k in range(0,13):      # 0 = the month under way
        t=today.year*12+today.month-1+k; lab=dt.date(t//12,t%12+1,1).strftime('%b%Y'); r,c,ok,s,so=one(t,rd(last),last,M); out['rain_'+lab]=r; out['rsrc_'+lab]=c; out['w_rain_'+lab]=ok
        if s is not None: out['snow_'+lab]=s; out['w_snow_'+lab]=so
        if 0<k<12:
            r,_,_,s,_=one(t,rd(last-1),last-1,M0 if M is None or M0 is None or M0[0]<M[0] else None); out['prev_rain_'+lab]=r
            if s is not None: out['prev_snow_'+lab]=s
    return rd(last),M and M[0],out
if __name__=='__main__':
    x,mi,o=build(dt.date.today()); np.savez_compressed(GD+'long_range.npz',**o); ms=[k[5:] for k in o if k.startswith('rain_')]
    print('long range: El Nino reading',round(x,2),'model issued',mi and f'{mi//12}-{mi%12+1:02d}','| rain source, tested, % of usual over the map:',{k:(str(o['rsrc_'+k]),int(o['w_rain_'+k]),round(100*float(o['rain_'+k].mean()))) for k in ms},'| snow:',{k:(int(o['w_snow_'+k]),round(100*float(o['snow_'+k].mean()))) for k in ms if 'snow_'+k in o})
