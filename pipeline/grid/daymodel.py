# Strong-tornado and ice-storm odds for storm days 2-6 after the GEFS run, from the GEFS control run's ingredients (gday_live.npz).
# Trained on 2000-2015, tested on 2016-2019 (see README). feats() must match the training exactly.
import numpy as np
def feats(k,x):
    x=np.nan_to_num(np.asarray(x,np.float32),nan=0,posinf=0,neginf=0)
    if k=='ef2':
        b=np.column_stack([np.log1p(np.clip(x[:,0],0,None)),np.log1p(np.clip(x[:,1],0,None)),x[:,2]/10,x[:,3]/10,np.log1p(np.clip(x[:,4],0,None)),np.log1p(np.clip(x[:,5],0,None)),x[:,6]/5,x[:,8]/10])
    else:
        b=np.column_stack([x[:,7]/5,x[:,8]/5,x[:,9]/5,np.log1p(np.clip(x[:,10],0,None)),np.log1p(np.clip(x[:,11],0,None)),np.log1p(np.clip(x[:,12],0,None)),(x[:,12]>0.5).astype(np.float32),((x[:,7]<0)&(x[:,9]>0)).astype(np.float32)])
    return np.column_stack([b,b**2/4])
def odds(M,k,day,x,usual):
    """M: day_model.npz, k: 'ef2' or 'ice', day: storm days after the run (1-6), x: that day's ingredients (squares, 13), usual: usual odds per square"""
    b,mu,sd=M[f'{k}_{day}_b'],M[f'{k}_{day}_mu'],M[f'{k}_{day}_sd']; u=np.clip(usual,1e-6,1-1e-6)
    z=np.log(u/(1-u))+((feats(k,x)-mu)/sd)@b[1:]+b[0]
    if k=='ice': z=z-float(M[f'{k}_{day}_c0'])      # ice storms were counted by whole states; keep the map's own usual level and only move it with the weather
    return 1/(1+np.exp(-z))
