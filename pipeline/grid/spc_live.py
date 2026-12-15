# Current SPC Day 1 probabilistic outlook (tornado, hail) on the map grid.
import io, re, zipfile, datetime as dt, numpy as np, requests, shapefile, sys
from matplotlib.path import Path
sys.path.insert(0,'/home/claude/grid'); import gridfeat as G
def day1(day=1):
    r=requests.get(f'https://www.spc.noaa.gov/products/outlook/day{day}otlk-shp.zip',timeout=60)
    if r.status_code!=200 or r.content[:2]!=b'PK': return None
    z=zipfile.ZipFile(io.BytesIO(r.content)); rr,cc=np.divmod(G.CELLS,G.M5.shape[1]); pts=np.column_stack([G.LON[cc],G.LAT[rr]])
    out={'issued':None}
    for hz in ('torn','hail','wind'):
        nm=[x for x in z.namelist() if re.match(rf'day{day}otlk_\d{{8}}_\d{{4}}_{hz}\.shp$',x)]
        if not nm: continue
        b=nm[0][:-4]; m=re.match(r'day\dotlk_(\d{8})_(\d{4})',b); out['valid']=dt.datetime.strptime(m.group(1),'%Y%m%d').date()+dt.timedelta(day-1); out['issued']=m.group(2)
        rd=shapefile.Reader(shp=io.BytesIO(z.read(b+'.shp')),shx=io.BytesIO(z.read(b+'.shx')),dbf=io.BytesIO(z.read(b+'.dbf')))
        flds=[f[0] for f in rd.fields[1:]]; A=np.zeros(G.NC)
        # an outlook day ends at 12 UTC the next morning, so the evening (01 UTC) update still belongs to the day before
        if len(rd) and 'EXPIRE' in flds:
            e=str(rd.record(0)['EXPIRE'])[:8]
            if re.fullmatch(r'\d{8}',e): out['valid']=dt.datetime.strptime(e,'%Y%m%d').date()-dt.timedelta(1)
        for sr in rd.shapeRecords():
            rec=dict(zip(flds,sr.record)); lab=str(rec.get('LABEL',rec.get('DN','')))
            try: pv=float(lab); pv=pv if pv<1 else pv/100
            except ValueError: continue
            sh=sr.shape; parts=list(sh.parts)+[len(sh.points)]; inside=np.zeros(len(pts),bool)
            for a,e in zip(parts[:-1],parts[1:]):
                ring=np.array(sh.points[a:e])
                if len(ring)>2: inside^=Path(ring).contains_points(pts)
            A[inside]=np.maximum(A[inside],pv)
        out[hz]=A
    return out
if __name__=='__main__':
    o=day1(); print(o['valid'],o['issued'],{k:float(v.max()) for k,v in o.items() if isinstance(v,np.ndarray)})
