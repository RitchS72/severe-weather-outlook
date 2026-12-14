# Live week-1 hurricane / tropical-storm features (same as training in hurr/htrain2.py)
import numpy as np
def logit(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def regf(x):
    mp=np.nanmin(x[:,:,0],0)
    return np.column_stack([np.clip(1013-mp,0,None),np.nanmax(x[:,:,1],0),np.nanmax(x[:,:,2],0)*10,np.log1p(np.nanmax(x[:,:,3],0)),
                            np.clip(1013-np.nanmin(x[:3,:,0],0),0,None),np.clip(1013-np.nanmin(x[3:,:,0],0),0,None)])
def feats(x,bw,kind,TM):
    K,KL,KR=TM['K'],TM['KL'],TM['KR']
    if kind=='old':
        y=x[:,K,:]
        return np.column_stack([logit(bw),np.clip(1013-np.nanmin(y[:,:,0],0),0,None),np.nanmax(y[:,:,1],0),np.nanmax(y[:,:,2],0)*10,np.log1p(np.nanmax(y[:,:,3],0))])
    F=regf(x); return np.column_stack([logit(bw),F[K],np.maximum(F[KL],F[KR])[:,:4]])
def predict(TM,h,xs,bw):
    M=TM[h]; return np.mean([M['m'].predict_proba((np.nan_to_num(feats(x,bw,M['kind'],TM))-M['mu'])/M['sd'])[:,1] for x in xs],0)
