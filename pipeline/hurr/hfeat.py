import sys; sys.path.insert(0,'/home/claude/gefs')
import numpy as np, datetime as dt, eccodes
from concurrent.futures import ThreadPoolExecutor
import gefsfeat as g
H=dict(np.load('/home/claude/hurr/hmask.npz')); R=H['R']
ST=g.MK and "AL AR AZ CA CO CT DE FL GA ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY ND NC OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()
COAST="TX LA MS AL FL GA SC NC VA MD DE NJ NY CT RI MA NH ME".split(); CI=[ST.index(s) for s in COAST]
LEADS=range(1,8); NEED=sorted({f for L in LEADS for f in g.steps(L)})
def crop(v): return v[H['i0']:H['i0']+H['ni'],H['j0']:H['j0']+H['nj']].astype(np.float32).copy()
def feats(P,U,V):
    out=np.full((7,len(COAST),4),np.nan,np.float32)
    for li,L in enumerate(LEADS):
        st=g.steps(L)
        if not all(f in P and f in U and f in V for f in st): continue
        p=np.stack([P[f] for f in st]).min(0)/100; w=np.stack([np.hypot(U[f],V[f]) for f in st]).max(0)
        for k,c in enumerate(CI):
            r=R==c; out[li,k]=[p[r].min(),w[r].max(),(w[r]>=25).mean(),(w[r]>=33).sum()]
    return out
def ref_cycle(date):
    ymd=date.strftime('%Y%m%d')+'00'; F={}
    def job(k):
        fn,var,lev={'p':('pres_msl','PRES','mean sea level'),'u':('ugrd_hgt','UGRD','10 m above ground'),'v':('vgrd_hgt','VGRD','10 m above ground')}[k]
        url=f'{g.REF}/{date.year}/{ymd}/c00/Days:1-10/{fn}_{ymd}_c00.grib2'
        t=g.get(url+'.idx'); sel={}
        for v,l,desc,s,e in g.parse_idx(t.decode()):
            if v==var and l==lev:
                f=g.fhr_of(desc)
                if f in NEED and f not in sel: sel[f]=(s,e)
        res={}
        def one(item):
            f,(s,e)=item; d=g.get(url,(s,e if e is not None else '')); h=eccodes.codes_new_from_message(d)
            a=eccodes.codes_get_values(h).reshape(eccodes.codes_get(h,'Nj'),eccodes.codes_get(h,'Ni')); eccodes.codes_release(h); return f,crop(a)
        with ThreadPoolExecutor(8) as ex: res=dict(ex.map(one,sel.items()))
        return k,res
    with ThreadPoolExecutor(3) as ex: F=dict(ex.map(job,'puv'))
    return feats(F['p'],F['u'],F['v'])
def live_cycle(date,mem):
    ymd=date.strftime('%Y%m%d'); F={'p':{},'u':{},'v':{}}
    def job(f):
        base=f'{g.LIVE}/gefs.{ymd}/00/atmos/pgrb2sp25/ge{mem}.t00z.pgrb2s.0p25.f{f:03d}'
        idx=g.parse_idx(g.get(base+'.idx').decode()); r={}
        for k,(var,lev) in {'p':('PRMSL','mean sea level'),'u':('UGRD','10 m above ground'),'v':('VGRD','10 m above ground')}.items():
            for v,l,desc,s,e in idx:
                if v==var and l==lev and desc.startswith(f'{f} hour fcst'):
                    h=eccodes.codes_new_from_message(g.get(base,(s,e if e is not None else '')))
                    r[k]=crop(eccodes.codes_get_values(h).reshape(eccodes.codes_get(h,'Nj'),eccodes.codes_get(h,'Ni'))); eccodes.codes_release(h); break
        return f,r
    with ThreadPoolExecutor(10) as ex:
        for f,r in ex.map(job,NEED):
            for k,a in r.items(): F[k][f]=a
    return feats(F['p'],F['u'],F['v'])
