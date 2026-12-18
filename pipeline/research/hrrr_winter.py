# HRRR 06Z run features (the same code the live map uses, hrrrfeat.py) for every cool-season day, for a winter wind model.
# Usage: python hrrr_winter.py START END OUTDIR   (dates YYYY-MM-DD; writes OUTDIR/h_YYYYMMDD.npz with day 1 and day 2 rows)
import sys, os, numpy as np, datetime as dt
sys.path.insert(0,'/home/claude/hrrr'); import hrrrfeat as HR
a,b,od=dt.date.fromisoformat(sys.argv[1]),dt.date.fromisoformat(sys.argv[2]),sys.argv[3]; os.makedirs(od,exist_ok=True); d=a
while d<=b:
    if d.month in(11,12,1,2,3):
        fn=f'{od}/h_{d:%Y%m%d}.npz'
        try:
            O=HR.run_features(d,'06',HR.WINDOWS['06'])
            if O: np.savez_compressed(fn,d1=O[0][0].astype(np.float32),d2=O[1][0].astype(np.float32)); print('saved',d,flush=True)
            else: print('missing',d,flush=True)
        except Exception as e: print('failed',d,repr(e)[:120],flush=True)
    d+=dt.timedelta(1)
