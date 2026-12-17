# Lake-effect snow ingredients: how long the wind runs over open Great Lakes water, how much warmer that water is than the air a mile up, moisture and model snow
import numpy as np, sys
from scipy import ndimage
for d in('grid','gefs'): sys.path.insert(0,f'/home/claude/{d}')
import gridfeat as G
r_,c_=np.divmod(G.CELLS,G.M5.shape[1]); CL,CO=50-.5*r_,-125+.5*c_
def load(path):
    z=np.load(path); return z['cells'],z['fetch'].astype(np.float32),z['near'].astype(np.float32)      # lakes in order Superior, Michigan, Huron, Ontario, Erie
def feats(T8,U8,V8,R8,T7,d,lake,Z):
    """T8.. (member, 34 steps, 9 lat 49..41, 20 lon -93..-74) in K, m/s, %; d (member, 8, 3, 57, 77); lake = 5 water temperatures in C"""
    cells,FE,NW=Z; n=len(cells); ii=np.clip(np.round(49-CL[cells]).astype(int),0,8); jj=np.clip(np.round(CO[cells]+93).astype(int),0,19); di=np.round((52-CL[cells])*2).astype(int); dj=np.round((CO[cells]+93)*2).astype(int); M=T8.shape[0]
    t8,u,v,rh,t7=(a[:,:,ii,jj].astype(np.float32) for a in(T8,U8,V8,R8,T7)); t8=t8-273.15; t7=t7-273.15; dr=(np.degrees(np.arctan2(-u,-v))%360); w=np.hypot(u,v); k=dr/10; a=np.floor(k).astype(int)%36; b=(a+1)%36; f=(k-np.floor(k))[...,None]; q=np.arange(n)
    F=FE[q,a]*(1-f)+FE[q,b]*f; near=NW[q,a]; dT=np.clip(np.asarray(lake,np.float32)-t8[...,None]-9,0,14); S=(F*dT).sum(-1)/100; fetch=F.sum(-1); dt=np.where(fetch>0,(F*(np.asarray(lake,np.float32)-t8[...,None])).sum(-1)/np.maximum(fetch,1),0); wf=np.clip(w/8,0,1.3); Q=S*wf*np.clip(rh/80,0,1.2)
    X=np.zeros((8,n,18),np.float32)
    for L in range(8):
        s=list(range(4*L+1,4*L+6)); g=Q[:,s]; e=[g.mean(1),g.max(1),np.sort(g,1)[:,-3],dt[:,s].max(1),fetch[:,s].mean(1)/100,rh[:,s].mean(1)/10,w[:,s].mean(1),t8[:,s].min(1),(t8[:,s]-t7[:,s]).mean(1),np.where(g.max(1)>0,np.take_along_axis(near[:,s],g.argmax(1)[:,None],1)[:,0],300)/100]
        p=np.stack([np.log1p(ndimage.maximum_filter(d[m,L,0],3)[di,dj]) for m in range(M)]); c=np.stack([np.log1p(ndimage.maximum_filter(d[m,L,1],3)[di,dj]) for m in range(M)]); t=d[:,L,2][:,di,dj]
        e+=[p,c,t]; e=[x.mean(0) for x in e]+[g.mean(1).std(0),g.mean(1).max(0),c.max(0),(g.max(1)*c).mean(0),(g.mean(1)>2).mean(0)]; X[L]=np.stack(e,1)
    return X
def water(T,day):
    """five lake temperatures for a date: newest day on file in the two weeks before"""
    import datetime as dt; o=[]
    for k in 'smhoe':
        for b in range(0,15):
            d=day-dt.timedelta(b); v=T.get((k,d.year,d.timetuple().tm_yday))
            if v is not None: break
        o.append(4. if v is None else v)
    return o
