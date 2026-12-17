# Heavy snow, any snow, blizzards, ice storms and freezing rain for today and tomorrow: the map's odds blended with NOAA's National Blend of Models (NBM).
# NBM part learned from winters 2022-2025, blend weights from Jan-Apr 2026; settings in winter_nbm.pkl. Nov-Apr only. If NBM can't be read the map keeps its own odds.
# National Blend of Models (NOAA), 07 UTC run: 24-hour snow and ice odds and gusts for storm day 1 (12Z-12Z) and day 2, averaged and peaked per map square
import sys,os,time,datetime as dt,numpy as np,eccodes
for d in('grid','gefs','hrrr'): sys.path.insert(0,f'/home/claude/{d}')
import gridfeat as G,gefsfeat as g
from concurrent.futures import ThreadPoolExecutor
B='https://noaa-nbm-grib2-pds.s3.amazonaws.com'; SN=['0.0254','0.1016','0.1524','0.2032','0.3048','0.4572']; IC=['0.254','2.54','6.35','12.7']
NAMES=[f'sn{x}_{a}' for x in SN for a in('mean','max')]+[f'ic{x}_{a}' for x in IC for a in('mean','max')]+['gust_mean','gust_max']
CM=None; N=None
def idx(txt):
    L=[l.split(':') for l in txt.strip().split('\n') if l]
    return [(p[3],p[4],':'.join(p[5:]).rstrip(':'),int(p[1]),int(L[i+1][1])-1 if i+1<len(L) else None) for i,p in enumerate(L)]
def setup(h):
    global CM,N
    la,lo=eccodes.codes_get_array(h,'latitudes'),(eccodes.codes_get_array(h,'longitudes')+180)%360-180; r=np.round((50-la)/.5).astype(int); c=np.round((lo+125)/.5).astype(int)
    ok=(r>=0)&(r<G.M5.shape[0])&(c>=0)&(c<G.M5.shape[1]); idx=-np.ones(G.M5.size,int); idx[G.CELLS]=np.arange(G.NC); CM=np.full(la.shape,-1); CM[ok]=idx[r[ok]*G.M5.shape[1]+c[ok]]; N=np.maximum(np.bincount(CM[CM>=0],minlength=G.NC),1)
def agg(x):
    k=(CM>=0)&(x<9000); m=np.bincount(CM[k],x[k],minlength=G.NC)/N; o=np.zeros(G.NC); np.maximum.at(o,CM[k],x[k]); return m,o
def field(url,s,e):
    h=eccodes.codes_new_from_message(g.get(url,(s,e if e is not None else '')))
    if CM is None: setup(h)
    eccodes.codes_set(h,'missingValue',9999); x=eccodes.codes_get_values(h)
    if eccodes.codes_get(h,'alternativeRowScanning'): x=x.reshape(-1,eccodes.codes_get(h,'Nx')).copy(); x[1::2]=x[1::2,::-1]; x=x.ravel()      # every other row is stored right to left
    eccodes.codes_release(h); return agg(x)
def day(d,cyc=7):
    out=np.full((2,G.NC,len(NAMES)),np.nan,np.float32)
    for L,f1 in((0,29),(1,53)):
        J=[]; u=lambda f:f'{B}/blend.{d:%Y%m%d}/{cyc:02d}/core/blend.t{cyc:02d}z.core.f{f:03d}.co.grib2'; t=g.get(u(f1)+'.idx')
        if t is None: continue
        for v,l,desc,s,e in idx(t.decode()):
            for nm,T,off in(('ASNOW',SN,0),('FICEAC',IC,2*len(SN))):
                if v==nm and l=='surface' and desc.startswith(f'{f1-24}-{f1} hour acc'):
                    for k,x in enumerate(T):
                        if f':prob >{x}:' in ':'+desc+':': J.append((off+2*k,u(f1),s,e))
        GU=[]
        for f in range(f1-21,f1+1,6 if L else 3):
            t=g.get(u(f)+'.idx')
            if t is None: continue
            for v,l,desc,s,e in idx(t.decode()):
                if v=='GUST' and l=='10 m above ground' and desc==f'{f} hour fcst': GU.append((u(f),s,e)); break
        if CM is None and J: field(*J[0][1:])
        with ThreadPoolExecutor(4) as ex:
            for (k,*_),(m,o) in zip(J,ex.map(lambda j:field(*j[1:]),J)): out[L,:,k]=m; out[L,:,k+1]=o
            q=list(ex.map(lambda a:field(*a),GU))
        if q: out[L,:,-2]=np.max([m for m,_ in q],0); out[L,:,-1]=np.max([o for _,o in q],0)
    return out

lg=lambda p:np.log(np.clip(p,1e-4,.9999)/(1-np.clip(p,1e-4,.9999))); sg=lambda x:1/(1+np.exp(-x))
def nbm_odds(M,x,c):
    """x = one lead of day(), c = normal chance for that day"""
    import gridfeat as G; r,k=np.divmod(G.CELLS,G.M5.shape[1]); x=x.astype(np.float32); P=x[:,:20]/100; g=x[:,20:]
    a=np.concatenate([lg(P),g/10,np.maximum(g-13,0)/5,lg(c)[:,None]],-1); a=np.concatenate([a,a[:,[0]]*g[:,[0]]/10,a[:,[4]]*g[:,[0]]/10],-1).astype(np.float32)
    b=np.concatenate([x,c[:,None],(50-.5*r)[:,None],(-125+.5*k)[:,None]],-1).astype(np.float32)
    return (lg(M['logit'].predict_proba(a)[:,1])+lg(M['trees'].predict_proba(b)[:,1]))/2
def blend(M,p,z): p=np.where(p<2e-4,1e-4,p).astype(float); return sg(M['w'][0]*lg(p)+M['w'][1]*z+M['b'])
def main():
    import joblib
    GD='/home/claude/grid/'; OUT=GD+'winter_blend.npz'
    if os.path.exists(OUT): os.remove(OUT)
    P=np.load(GD+'pred.npz',allow_pickle=True); X=np.load(GD+'pred_extra.npz'); d=dt.date.fromisoformat(str(P['run']))
    if d.month not in(11,12,1,2,3,4): print('winter blend: off season'); return
    Q=joblib.load(GD+'winter_nbm.pkl'); C=np.load(GD+'clim_f16.npz')['clim']; CX=np.load(GD+'clim_extra_f16.npz')['clim']; cl={'snow_days':C[6],'ice_days':C[7],'blizzard_days':C[8],'snow_any':CX[1],'frzr':CX[2]}; mp={'snow_days':P['day'][6],'ice_days':P['day'][7],'blizzard_days':P['day'][8],'snow_any':X['day'][1],'frzr':X['day'][2]}
    x=day(d); T=[(0,0,x[0]),(1,1,x[1])] if np.isfinite(x[0]).all() else None; src=f'{d} 07Z'
    if T is None: y=day(d-dt.timedelta(1)); T=[(0,1,y[1])]; src=f'{d-dt.timedelta(1)} 07Z'      # this morning's run is not out yet: yesterday's still covers today
    O={}
    for i,L,v in T:
        if not np.isfinite(v).all(): continue
        j=min((d+dt.timedelta(i)).timetuple().tm_yday-1,366)
        for n in cl: O[f'day{i}|{n}']=blend(Q[n,L],mp[n][i],nbm_odds(Q[n,L],v,cl[n][j].astype(np.float32))).astype(np.float32)
    for i in(0,1):       # heavy snow can't be likelier than any snow, nor an ice storm likelier than freezing rain
        if f'day{i}|frzr' in O: O[f'day{i}|frzr']=np.maximum(O[f'day{i}|frzr'],O[f'day{i}|ice_days'])
        if f'day{i}|snow_any' in O: O[f'day{i}|snow_any']=np.maximum(O[f'day{i}|snow_any'],O[f'day{i}|snow_days'])
    if O: np.savez(OUT,run=str(d),**O)
    print('winter blend',d,'NBM',src,{k:f'{100*v.max():.0f}%' for k,v in O.items()})
if __name__=='__main__': main()
