# GEFS v12 reforecast, daily runs 2000-2019, control member -> storm-day ingredients for days 2-7 at each map square
# (strong tornadoes and ice storms). Usage: python gefsday.py YEAR PART(0/1) OUTDIR   -> OUTDIR/d_YYYYMMDD.npz
import sys, os, numpy as np, datetime as dt
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,os.path.dirname(__file__)); from gefs35 import fetch, get, REF, CL
LEADS=range(2,8)
V={'cape':('cape_sfc','CAPE','surface'),'hlcy':('hlcy_hgt','HLCY','3000-0 m above ground'),'u10':('ugrd_hgt','UGRD','10 m above ground'),'v10':('vgrd_hgt','VGRD','10 m above ground'),
   'u5':('ugrd_pres_abv700mb','UGRD','500 mb'),'v5':('vgrd_pres_abv700mb','VGRD','500 mb'),'u8':('ugrd_pres','UGRD','850 mb'),'v8':('vgrd_pres','VGRD','850 mb'),
   't2':('tmp_2m','TMP','2 m above ground'),'q2':('spfh_2m','SPFH','2 m above ground'),'t8':('tmp_pres','TMP','850 mb'),'apcp':('apcp_sfc','APCP','surface')}
FEAT=['cape_max','hlcy_max','shear6_max','shear8_max','cxh_max','stp_max','q2_max','t2_min','t2_max','t850_max','precip','cold_precip','frz_precip']
def steps(L): return [24*L-6,24*L,24*L+6,24*L+12]      # a storm day runs 12Z to 12Z
def one(run):
    ymd=run.strftime('%Y%m%d')+'00'; F={}
    def job(k):
        stem,var,lev=V[k]; return k,fetch(f'{REF}/{run.year}/{ymd}/c00/Days:1-10/{stem}_{ymd}_c00.grib2',var,lev,24*min(LEADS)-12,24*max(LEADS)+12)
    with ThreadPoolExecutor(12) as ex:
        for k,d in ex.map(job,V): F[k]=d
    out=np.full((len(LEADS),len(CL),len(FEAT)),np.nan,np.float32)
    for li,L in enumerate(LEADS):
        st=steps(L)
        try: g=lambda k:np.stack([F[k][h] for h in st])
        except KeyError: continue
        try:
            cape,hl,t2,q2,t8=g('cape'),g('hlcy'),g('t2'),g('q2'),g('t8'); s6=np.hypot(g('u5')-g('u10'),g('v5')-g('v10')); s8=np.hypot(g('u8')-g('u10'),g('v8')-g('v10'))
            ap=np.stack([F['apcp'].get(h,np.zeros(len(CL),np.float32)) for h in st])      # 6-hour totals
        except KeyError: continue
        cxh=cape*np.clip(hl,0,None)/1e4; stp=(cape/1500)*(np.clip(hl,0,None)/150)*np.clip(s6/20,0,1.5)*(s6>=12.5)
        cold=t2<273.65; frz=(t2<273.15)&(t8>273.15)
        out[li]=np.column_stack([cape.max(0),hl.max(0),s6.max(0),s8.max(0),cxh.max(0),stp.max(0),q2.max(0)*1000,t2.min(0)-273.15,t2.max(0)-273.15,t8.max(0)-273.15,ap.sum(0),(ap*cold).sum(0),(ap*frz).sum(0)])
    return out
if __name__=='__main__':
    year,part,od=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; os.makedirs(od,exist_ok=True); lim=int(sys.argv[4]) if len(sys.argv)>4 else 9999
    d=dt.date(year,1,1) if part==0 else dt.date(year,7,1); end=dt.date(year,7,1) if part==0 else dt.date(year+1,1,1); k=0
    while d<end and k<lim:
        fn=f'{od}/d_{d:%Y%m%d}.npz'
        if not os.path.exists(fn):
            try: X=one(d); np.savez_compressed(fn,x=X.astype(np.float16)); print('saved',d,int(np.isfinite(X[:,:,0]).all(1).sum()),flush=True)
            except Exception as e: print('failed',d,repr(e)[:150],flush=True)
        d+=dt.timedelta(1); k+=1
