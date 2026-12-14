# Prints what is new since the last build: "GEFS <date>" and/or "HRRR <date> <cycle>", or nothing.
import sys, json, os, datetime as dt
sys.path.insert(0,'/home/claude/gefs'); import gefsfeat as g
st=json.load(open('/home/claude/grid/state.json')) if os.path.exists('/home/claude/grid/state.json') else {}
now=dt.datetime.utcnow(); out=[]
for k in range(3):
    d=(now-dt.timedelta(days=k)).date()
    if g.get(f'{g.LIVE}/gefs.{d:%Y%m%d}/00/atmos/pgrb2bp5/gep10.t00z.pgrb2b.0p50.f384.idx') is not None:
        if st.get('gefs')!=str(d): out.append(f'GEFS {d}')
        gefs=str(d); break
best=None
for k in range(0,40,1):
    t=now-dt.timedelta(hours=k)
    if t.hour%6: continue
    u=f'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf48.grib2.idx'
    if g.get(u) is not None: best=f'{t:%Y-%m-%d} {t:%H}'; break
if best and st.get('hrrr')!=best: out.append(f'HRRR {best}')
for k in range(1,6):
    t=now-dt.timedelta(hours=k)
    if g.get(f'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf18.grib2.idx') is not None:
        if st.get('hourly')!=f'{t:%Y-%m-%d %H}': out.append(f'HOURLY {t:%Y-%m-%d %H}')
        break
print('\n'.join(out))
