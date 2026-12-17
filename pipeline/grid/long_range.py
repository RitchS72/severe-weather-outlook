# Monthly rain and snow outlook -> long_range.npz: each coming month's share of the usual amount, only for months where testing beat the average.
# Rain  Jan Feb Mar Nov Dec: El Nino / La Nina effect (learned 1951-2026, tested with the years around each target left out)   Apr May Jul Oct: NOAA's seasonal models (NMME, issued around the 8th)
# Snow  Feb Mar Nov Dec: El Nino / La Nina effect. Other months: nothing tested beat the average, so nothing is written and the map shows the average.
import io, time, requests, numpy as np, datetime as dt
GD='/home/claude/grid/'; C=np.load(GD+'longrange.npz'); G_=None
import sys; sys.path.insert(0,GD); import gridfeat as G
r,c=np.divmod(G.CELLS,G.M5.shape[1]); CL,CO=50-.5*r,(-125+.5*c)%360
RL={10:4,11:5,0:5,1:6,2:5}; SL={10:4,11:5,1:6,2:6}; NL={3:6,4:6,6:4,9:4}      # how many months ahead each has tested well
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
def model(today):      # newest NOAA seasonal model blend: (issue month, rain rate departures by month on the app's squares)
    import netCDF4
    for back in(0,1):
        t=today.year*12+today.month-1-back; y,m=t//12,t%12+1; q=get(f'https://ftp.cpc.ncep.noaa.gov/NMME/realtime_anom/ENSMEAN/{y}{m:02d}0800/NMME.prate.{y}{m:02d}.ENSMEAN.anom.nc')
        if q is None: continue
        d=netCDF4.Dataset('n.nc',memory=q.content); A=np.ma.filled(d['fcst'][:].astype(float),np.nan).squeeze(); la=np.array(d['lat'][:],float); lo=np.array(d['lon'][:],float)
        if la[0]>la[-1]: A=A[:,::-1]; la=la[::-1]
        Y=(CL-la[0])/(la[1]-la[0]); X=(CO-lo[0])/(lo[1]-lo[0]); i=np.floor(Y).astype(int); j=np.floor(X).astype(int); a,b=Y-i,X-j
        return t,A[:,i,j]*(1-a)*(1-b)+A[:,i+1,j]*a*(1-b)+A[:,i,j+1]*(1-a)*b+A[:,i+1,j+1]*a*b
def build(today,S=None,M=None):
    S=S or nino(); last=max(S); x=float(np.clip(np.mean([S[last-k] for k in range(3)]),-2.5,2.5)); M=M if M is not None else model(today); out={}
    for k in range(1,13):
        t=today.year*12+today.month-1+k; m=t%12; lab=dt.date(t//12,m+1,1).strftime('%b%Y'); lag=t-last
        if m in RL and 1<=lag<=RL[m]: out['rain_'+lab]=np.clip(1+C[f'r{m}_{lag}'].astype(np.float32)*(x-float(C[f'rx{m}_{lag}'])),.4,2.2); out['rsrc_'+lab]='lr_en'
        elif m in NL and M is not None and 1<=t-M[0]<=NL[m] and t-M[0]<len(M[1]) and np.isfinite(M[1][t-M[0]]).all(): out['rain_'+lab]=np.clip(1+smooth(M[1][t-M[0]])*C['nm'][m],.4,2.2); out['rsrc_'+lab]='lr_nm'
        if m in SL and 1<=lag<=SL[m]: out['snow_'+lab]=np.clip(1+C[f's{m}_{lag}'].astype(np.float32)*(x-float(C[f'sx{m}_{lag}'])),.5,1.6)**2
    return x,M and M[0],out
if __name__=='__main__':
    x,mi,o=build(dt.date.today()); np.savez_compressed(GD+'long_range.npz',**o); print('long range: El Nino reading',round(x,2),'model issued',mi and f'{mi//12}-{mi%12+1:02d}','rain',[k[5:] for k in o if k.startswith('rain_')],'snow',[k[5:] for k in o if k.startswith('snow_')])
