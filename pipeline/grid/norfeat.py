# Nor'easter ingredients from GEFS members (1-degree pressure and wind, half-degree precipitation), one row per northeast map square and day
import numpy as np, json, sys
from scipy import ndimage
for d in('grid','gefs'): sys.path.insert(0,f'/home/claude/{d}')
import gridfeat as G
r_,c_=np.divmod(G.CELLS,G.M5.shape[1]); CL,CO=50-.5*r_,-125+.5*c_
ST=set('ME NH VT MA RI CT NY NJ PA DE MD DC VA NC WV'.split()); NEC=np.array([i for i,n in enumerate(json.load(open('/home/claude/grid/cell_names.json'))) if n[-2:] in ST])
la1=np.arange(52,23,-1.); lo1=np.arange(-93,-54,1.); LO,LA=np.meshgrid(lo1,la1); BOX=(LA>=30)&(LA<=45.5)&(-LO<=85-(LA-30))&(-LO>=74-(LA-30)*10/15)
ci=np.round(52-CL[NEC]).astype(int); cj=np.round(CO[NEC]+93).astype(int); di=np.round((52-CL[NEC])*2).astype(int); dj=np.round((CO[NEC]+93)*2).astype(int)
def low(q,u,v):
    """strongest low that fits the nor'easter rules of Hirsch et al. (2001): closed, inside the East Coast box, 20 kt+ easterly flow on its north side"""
    mn=ndimage.minimum_filter(q,7,mode='nearest')==q; ring=ndimage.uniform_filter(q,9,mode='nearest'); sp=np.hypot(u,v); b=None
    for i,j in zip(*np.nonzero(mn&BOX)):
        if ring[i,j]-q[i,j]<3 or q[i,j]>1012: continue
        ne=(np.abs(LA-LA[i,j])<=6)&(np.abs(LO-LO[i,j])<=7.5)&(LA>=LA[i,j]-1)&(u<-3); s=sp[ne].max() if ne.any() else 0
        if s>=10.3 and (b is None or q[i,j]<b[2]): b=(float(LA[i,j]),float(LO[i,j]),float(q[i,j]),float(s))
    return b
def feats(p,u,v,d):
    """p,u,v (member, 34 steps of 6 h, 29, 39); d (member, 8 days, 3, 57, 77) = precipitation, cold precipitation, temperature"""
    M=p.shape[0]; lw=[[low(p[m,s],u[m,s],v[m,s]) for s in range(34)] for m in range(M)]; X=np.zeros((8,len(NEC),15),np.float32); flag=np.zeros((8,M)); trk=np.full((8,M,4),np.nan)
    for L in range(8):
        s0=list(range(4*L+1,4*L+6)); F=np.zeros((M,len(NEC),9),np.float32)      # 12Z to 12Z
        for m in range(M):
            have=[lw[m][s] for s in s0 if lw[m][s]]
            if len(have)>=2:
                flag[L,m]=1; b=min(have,key=lambda a:a[2]); trk[L,m]=b; dist=np.min([np.hypot((CL[NEC]-a[0])*111,(CO[NEC]-a[1])*111*np.cos(np.radians(a[0]))) for a in have],0); F[m,:,0]=1; F[m,:,1]=np.exp(-dist/400); F[m,:,2]=np.clip(1015-b[2],0,60)*np.exp(-dist/500)
            sp=ndimage.maximum_filter(np.hypot(u[m][s0],v[m][s0]).max(0),3); F[m,:,3]=sp[ci,cj]; F[m,:,4]=-ndimage.minimum_filter(u[m][s0].min(0),3)[ci,cj]
            F[m,:,5]=np.log1p(ndimage.maximum_filter(d[m,L,0],3)[di,dj]); F[m,:,6]=np.log1p(ndimage.maximum_filter(d[m,L,1],3)[di,dj]); F[m,:,7]=d[m,L,2][di,dj]; F[m,:,8]=np.log1p(d[m,L,1][di,dj])
        X[L,:,:9]=F.mean(0); X[L,:,9]=F[:,:,3].max(0); X[L,:,10]=F[:,:,6].max(0); X[L,:,11]=F[:,:,5].std(0); X[L,:,12]=F[:,:,6].std(0); X[L,:,13]=F[:,:,7].std(0); X[L,:,14]=(F[:,:,0]*F[:,:,6]).mean(0)
    return X,flag,trk
def from_file(f):
    z=np.load(f); p=z['p']; p=p.astype(np.float32)/20+1000 if p.dtype==np.int16 else p; return feats(p,z['u'].astype(np.float32),z['v'].astype(np.float32),z['d'].astype(np.float32))
