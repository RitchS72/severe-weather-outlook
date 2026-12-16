# Today's EF2+ odds and EXPERIMENTAL EF3+ odds. Chance of an EF3+ tornado within 25 miles = the map's tornado odds x the chance that a tornado in this
# morning's forecast environment becomes violent. The second part was learned from 21,915 EF1+ tornadoes, 1979-2022 (ERA5 weather history;
# fitted on 1979-2020) and checked on HRRR morning forecasts for 2021-2026. Settings are in violent.json. Writes violent.npz (today only).
# If HRRR can't be read, nothing is written and the map keeps the older GEFS-based EF3+ odds.
import sys, os, json, datetime as dt, numpy as np
for d in ('gefs','hrrr','grid'): sys.path.insert(0,f'/home/claude/{d}')
from concurrent.futures import ThreadPoolExecutor
GD='/home/claude/grid/'; OUT=GD+'violent.npz'
F={'cape':('CAPE','255-0 mb above ground'),'mlcape':('CAPE','90-0 mb above ground'),'srh1':('HLCY','1000-0 m above ground'),'srh3':('HLCY','3000-0 m above ground'),
   'u6':('VUCSH','0-6000 m above ground'),'v6':('VVCSH','0-6000 m above ground'),'u1':('VUCSH','0-1000 m above ground'),'v1':('VVCSH','0-1000 m above ground'),
   'ust':('USTM','0-6000 m above ground'),'vst':('VSTM','0-6000 m above ground'),'lcl':('HGT','level of adiabatic condensation from sfc'),'u5':('UGRD','500 mb'),'v5':('VGRD','500 mb'),'td':('DPT','2 m above ground')}
def ingredients(day,cyc):
    """Strongest grid point per map square at 18, 21, 00 and 03 UTC of the storm day -> [cape,srh1,srh3,sh1,sh6,lcl,motion,w500,td2]"""
    import eccodes, hrrrfeat as HR, gefsfeat as g, gridfeat as G
    hrs=[h-int(cyc) for h in (18,21,24,27)]
    def job(f):
        url=f'{HR.BASE}/hrrr.{day:%Y%m%d}/conus/hrrr.t{cyc}z.wrfsfcf{f:02d}.grib2'; t=g.get(url+'.idx')
        if t is None: return None
        w={}
        for v,l,desc,s,e in g.parse_idx(t.decode()):
            if desc!=f'{f} hour fcst': continue
            for k,(a,b) in F.items():
                if v==a and l==b and k not in w: w[k]=(s,e)
        if len(w)<len(F): return None
        o={}
        for k,(s,e) in w.items():
            h=eccodes.codes_new_from_message(g.get(url,(s,e if e is not None else '')))
            if HR.CM is None: HR.CM=HR.ensure_map(h)
            o[k]=eccodes.codes_get_values(h).astype(np.float32); eccodes.codes_release(h)
        return o
    with ThreadPoolExecutor(4) as ex: H=list(ex.map(job,hrs))
    if any(o is None for o in H): return None
    cm=HR.CM; ok=np.flatnonzero(cm>=0); R=np.zeros((G.NC,9),np.float32); best=np.full(G.NC,-1.)
    for o in H:
        s6=np.hypot(o['u6'],o['v6']); key=np.clip(o['mlcape']/1500,0,None)*np.clip((2000-o['lcl'])/1000,0,1)*np.clip(o['srh1']/150,0,None)*np.clip(s6/20,0,1.5)*(s6>=12.5)+o['mlcape']*1e-7
        od=ok[np.argsort(key[ok],kind='stable')]; pt=np.full(G.NC,-1); pt[cm[od]]=od; w=(pt>=0)&(key[pt]>best); best[w]=key[pt[w]]
        for j,v in enumerate([o['cape'],o['srh1'],o['srh3'],np.hypot(o['u1'],o['v1']),s6,o['lcl'],np.hypot(o['ust'],o['vst']),np.hypot(o['u5'],o['v5']),o['td']-273.15]): R[w,j]=v[pt[w]]
    return R
def given_tornado(R,M):
    """Chance that an EF1+ tornado in this environment is EF3+"""
    c,s1,s3,d1,d6,l,m,w=[R[:,j].astype(np.float64) for j in range(8)]; p=lambda v:np.clip(v,0,None)
    stp=(c/1500)*np.clip((2000-l)/1000,0,1)*(p(s1)/150)*np.where(d6<12.5,0,np.clip(d6/20,0,1.5))
    X=np.column_stack([np.log(p(c)+200),np.log(p(s1)+40),np.log(p(s3)+60),d1,d6,l,np.log(p(stp)+.1),m,w])
    z=M['b0']+((np.nan_to_num(X)-M['hrrr_mean'])/M['hrrr_sd'])@np.array(M['b']); return 1/(1+np.exp(-z))
def given_ef2(R,M):
    """Chance that an EF1+ tornado in this environment is EF2+"""
    R=np.nan_to_num(R); c,_,s3,_,d6,l,_,w,td=[R[:,j].astype(np.float64) for j in range(9)]; lc=np.log(np.clip(c,0,None)+200)
    X=np.column_stack([lc,np.log(np.clip(s3,0,None)+60),d6,l,td,w,lc*d6/10]); return 1/(1+np.exp(-(M['b0']+((X-M['hrrr_mean'])/M['hrrr_sd'])@np.array(M['b']))))
def main():
    if os.path.exists(OUT): os.remove(OUT)
    M=json.load(open(GD+'violent.json')); P=np.load(GD+'pred.npz',allow_pickle=True); day=dt.date.fromisoformat(str(P['run'])); R=None
    for cyc in ('12','06','00'):
        try: R=ingredients(day,cyc)
        except Exception as e: print('violent: run skipped',day,cyc,repr(e)[:100]); R=None
        if R is not None: break
    if R is None: print('violent: no HRRR run for today yet, keeping the older EF3+ odds'); return
    q=given_tornado(R,M); p=np.clip(P['day'][0,0]*M['scale']*q,0,1)
    t=P['day'][0,0]; p2=np.minimum(np.maximum(np.clip(t*M['ef2']['scale']*given_ef2(R,M['ef2']),0,1),p),np.maximum(t,p))      # EF3+ <= EF2+ <= all tornadoes
    np.savez(OUT,p2=p2.astype(np.float32),p=p.astype(np.float32),q=q.astype(np.float32),run=str(day),hrrr=f'{day} {cyc}'); print('violent tornado odds',day,cyc+'Z','highest',f'{100*p.max():.2f}%','EF2+',f'{100*p2.max():.2f}%')
if __name__=='__main__': main()
