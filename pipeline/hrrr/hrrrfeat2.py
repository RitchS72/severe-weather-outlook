# Extra HRRR ingredients per cell and valid day: low-level rotation, tornado ingredients (STP-like), snow and ice totals.
import sys; sys.path.insert(0,'/home/claude/hrrr'); sys.path.insert(0,'/home/claude/grid'); sys.path.insert(0,'/home/claude/gefs')
import numpy as np, eccodes, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import hrrrfeat as HR, gefsfeat as g, gridfeat as G
B=HR.BASE
INST={'cape':('CAPE','90-0 mb above ground'),'srh1':('HLCY','1000-0 m above ground'),
      'u6':('VUCSH','0-6000 m above ground'),'v6':('VVCSH','0-6000 m above ground'),
      'lcl':('HGT','level of adiabatic condensation from sfc')}
FEAT2=['uh03','stp','stp_n','srh1','cape_ml','shear6','lcl_min','snow_in','ice_mm']
STEPS={18,21,0,3}; UHH=set(range(16,24))|{0,1,2,3,4}
def run_features2(date,cyc='06',windows=None):
    ymd=date.strftime('%Y%m%d'); W=windows or {0:(range(7,31),1),1:(range(31,49),2)}
    hrs=sorted({f for rg,_ in W.values() for f in rg}); acc_h=sorted({min(rg)-1 for rg,_ in W.values()}|{max(rg) for rg,_ in W.values()})
    def job(f):
        url=f'{B}/hrrr.{ymd}/conus/hrrr.t{cyc}z.wrfsfcf{f:02d}.grib2'; t=g.get(url+'.idx')
        if t is None: return f,None
        idx=g.parse_idx(t.decode()); want={}
        for v,l,desc,s,e in idx:
            if v=='MXUPHL' and l=='3000-0 m above ground' and 'max' in desc and f in hrs and (int(cyc)+f)%24 in UHH: want['uh03']=(s,e)
            if (int(cyc)+f)%24 in STEPS and f in hrs:
                for k,(vv,ll) in INST.items():
                    if v==vv and l==ll and desc==f'{f} hour fcst' and k not in want: want[k]=(s,e)
            if f in acc_h and v in ('ASNOW','FRZR') and l=='surface' and 'acc' in desc and (desc.startswith('0-')):
                want[v.lower()]=(s,e)
        out={}
        for k,(s,e) in want.items():
            h=eccodes.codes_new_from_message(g.get(url,(s,e if e is not None else '')))
            if HR.CM is None: HR.CM=HR.ensure_map(h)
            x=eccodes.codes_get_values(h); eccodes.codes_release(h); out[k]=x.astype(np.float32)
        return f,out
    H={}
    with ThreadPoolExecutor(8) as ex:
        need=sorted({f for f in hrs if (int(cyc)+f)%24 in (STEPS|UHH)}|set(acc_h))
        for f,o in ex.map(job,need):
            if o is None and f in hrs: return None
            H[f]=o or {}
    OUT={}
    for doff,(rg,mlead) in W.items():
        hs=[f for f in rg if 'uh03' in H.get(f,{})]
        uh03=HR.agg_max(np.max([H[f]['uh03'] for f in hs],0)) if hs else np.zeros(G.NC)
        st=[f for f in rg if 'cape' in H.get(f,{})]
        stp=None; srh=None; cape=None; sh6=None; sh1=None; lcl=None
        for f in st:
            o=H[f]; s6=np.hypot(o['u6'],o['v6'])
            stpv=np.clip(o['cape']/1500,0,None)*np.clip((2000-o['lcl'])/1000,0,1)*np.clip(o['srh1']/150,0,None)*np.clip(s6/20,0,1.5)*(s6>=12.5)
            stp=stpv if stp is None else np.maximum(stp,stpv); srh=o['srh1'] if srh is None else np.maximum(srh,o['srh1'])
            cape=o['cape'] if cape is None else np.maximum(cape,o['cape']); sh6=s6 if sh6 is None else np.maximum(sh6,s6)
            lc=np.where(o['cape']>250,o['lcl'],5000); lcl=lc if lcl is None else np.minimum(lcl,lc)
        a0,a1=min(rg)-1,max(rg)
        def acc(k,scale):
            if k in H.get(a1,{}) and k in H.get(a0,{}): return HR.agg_mean(np.clip(H[a1][k]-H[a0][k],0,None)*scale)
            if k in H.get(a1,{}): return HR.agg_mean(H[a1][k]*scale)
            return np.zeros(G.NC)
        stp_c=HR.agg_max(stp)
        lmin=-HR.agg_max(-lcl)
        row=np.column_stack([uh03,stp_c,HR.nb(stp_c),HR.agg_max(srh),HR.agg_max(cape),HR.agg_max(sh6),lmin,acc('asnow',39.37),acc('frzr',1.0)]).astype(np.float32)
        OUT[doff]=(row,mlead)
    return OUT
