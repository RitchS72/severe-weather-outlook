# NHC tropical cyclone wind speed probabilities (NDFD grids) -> per-cell 6-hour chances of 34 kt (tropical-storm-force) and 64 kt (hurricane-force) winds.
import numpy as np, eccodes, datetime as dt, os, sys, requests, io
sys.path.insert(0,'/home/claude/grid'); import gridfeat as G
BASE='https://tgftp.nws.noaa.gov/SL.us008001/ST.opnl/DF.gr2/DC.ndfd/AR.conus'
LUT=-np.ones(G.M5.size,int); LUT[G.CELLS]=np.arange(G.NC)
MAPF='/home/claude/grid/nhc_map.npy'
def msgs(raw):
    f=io.BytesIO(raw); out=[]
    while True:
        h=eccodes.codes_grib_new_from_file(f) if False else None
        break
    return out
def unfold(h,v):       # NOAA stores every other row of these grids right to left; put them back in order
    if not eccodes.codes_get(h,'alternativeRowScanning'): return v
    v=v.reshape(-1,eccodes.codes_get(h,'Nx')).copy(); v[1::2]=v[1::2,::-1]; return v.ravel()
def read(url):
    r=requests.get(url,timeout=90); r.raise_for_status(); raw=r.content; out=[]; i=0
    while True:
        j=raw.find(b'GRIB',i)
        if j<0: break
        n=int.from_bytes(raw[j+8:j+16],'big'); h=eccodes.codes_new_from_message(raw[j:j+n]); i=j+n
        ref=dt.datetime.strptime(f"{eccodes.codes_get(h,'dataDate')}{eccodes.codes_get(h,'dataTime'):04d}",'%Y%m%d%H%M')
        a,b=[int(x) for x in str(eccodes.codes_get(h,'stepRange')).split('-')] if '-' in str(eccodes.codes_get(h,'stepRange')) else (0,int(eccodes.codes_get(h,'stepRange')))
        v=unfold(h,eccodes.codes_get_values(h))
        if not os.path.exists(MAPF):
            la=eccodes.codes_get_array(h,'latitudes'); lo=eccodes.codes_get_array(h,'longitudes'); lo=np.where(lo>180,lo-360,lo)
            rr=np.round((G.LAT[0]-la)/0.5).astype(int); cc=np.round((lo-G.LON[0])/0.5).astype(int)
            ok=(rr>=0)&(rr<G.M5.shape[0])&(cc>=0)&(cc<G.M5.shape[1]); k=np.full(la.size,-1); k[ok]=LUT[rr[ok]*G.M5.shape[1]+cc[ok]]
            np.save(MAPF,k)
        eccodes.codes_release(h); out.append((ref,a,b,v))
    return out
def cellmax(v):
    k=np.load(MAPF); m=(k>=0)&(v<9000); o=np.zeros(G.NC,np.float32); np.maximum.at(o,k[m],v[m].astype(np.float32)); return o/100
def run():
    res={}
    for thr in ('34','64'):
        wins={}
        for vp in ('001-003','004-007'):
            try:
                for ref,a,b,v in read(f'{BASE}/VP.{vp}/ds.tcwspdabv{thr}i.bin'): wins[(ref,a,b)]=cellmax(v)
            except Exception as e: print('nhc fetch',thr,vp,e)
        cum=None
        for vp in ('004-007','001-003'):
            try:
                c=read(f'{BASE}/VP.{vp}/ds.tcwspdabv{thr}c.bin')
                if c: ref,a,b,v=max(c,key=lambda x:x[2]); cum=cellmax(v); break
            except Exception as e: print('nhc fetch c',thr,vp,e)
        res[thr]=(wins,cum)
    keys=sorted(res['64'][0]) or sorted(res['34'][0])
    if not keys: return None
    ref=keys[0][0]
    T=[(ref+dt.timedelta(hours=a)) for _,a,b in keys]
    I34=np.stack([res['34'][0].get(k,np.zeros(G.NC,np.float32)) for k in keys]); I64=np.stack([res['64'][0].get(k,np.zeros(G.NC,np.float32)) for k in keys])
    C34=res['34'][1] if res['34'][1] is not None else I34.max(0); C64=res['64'][1] if res['64'][1] is not None else I64.max(0)
    active=bool(max(I34.max(),C34.max())>=0.01)
    np.savez('/home/claude/grid/nhc.npz',ref=str(ref),times=np.array([t.isoformat() for t in T]),i34=I34,i64=I64,c34=C34,c64=C64,active=active)
    print('nhc',ref,'windows',len(T),'active',active,'max34',round(float(C34.max()),2),'max64',round(float(C64.max()),2))
    return active
if __name__=='__main__': run()
