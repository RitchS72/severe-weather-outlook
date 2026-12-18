# Sea surface temperatures for the hurricane map: the latest NOAA daily analysis (OISST v2.1), days 1-7 and weeks 1-4 from the GEFS control
# run's change in sea temperature added to it, the rest of this month and the next 12 months from NOAA's seasonal models (NMME ensemble mean
# anomaly) on top of the 1991-2020 average. 0-52 N, 150-15 W at 0.25 degrees. Writes sst/<frame>.json, loaded by the page only when shown.
import os, sys, io, json, base64, datetime as dt, numpy as np, requests, netCDF4 as N, eccodes, calendar
GD='/home/claude/grid/'; OUT=GD+'sst'; os.makedirs(OUT,exist_ok=True); S=requests.Session()
CZ=np.load(GD+'sst_clim.npz'); CLIM=np.where(CZ['c']==-32768,np.nan,CZ['c']/100.); LAT0,LON0,STEP=float(CZ['lat0']),float(CZ['lon0']),float(CZ['step']); NR,NCOL=CLIM.shape[1:]
LAT=LAT0+STEP*np.arange(NR); LON=LON0+STEP*np.arange(NCOL)
def get(url,**k):
    r=S.get(url,timeout=120,**k); r.raise_for_status(); return r.content
def oisst():
    for back in range(1,8):
        d=dt.date.today()-dt.timedelta(back)
        for kind in('_preliminary',''):
            try: b=get(f'https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/{d:%Y%m}/oisst-avhrr-v02r01.{d:%Y%m%d}{kind}.nc')
            except Exception: continue
            x=N.Dataset('m',memory=b); lat=x['lat'][:]; lon=x['lon'][:]; r0=int(np.argmin(abs(lat-LAT0))); c0=int(np.argmin(abs(lon-(LON0+360))))
            s=x['sst'][0,0,r0:r0+NR,c0:c0+NCOL]; a=x['anom'][0,0,r0:r0+NR,c0:c0+NCOL]; ice=x['ice'][0,0,r0:r0+NR,c0:c0+NCOL]
            s=np.ma.filled(s.astype(float),np.nan); return d,s,np.ma.filled(a.astype(float),np.nan)
    raise RuntimeError('no OISST')
GE='https://noaa-gefs-pds.s3.amazonaws.com'
def gefs_sfc(run,f):      # GEFS control surface temperature (= sea temperature over water), C, on our grid (nearest 0.5 degree point)
    url=f'{GE}/gefs.{run:%Y%m%d}/00/atmos/pgrb2bp5/gec00.t00z.pgrb2b.0p50.f{f:03d}'; idx=get(url+'.idx').decode().strip().split('\n')
    for i,l in enumerate(idx):
        p=l.split(':')
        if p[3]=='TMP' and p[4]=='surface':
            e=int(idx[i+1].split(':')[1])-1 if i+1<len(idx) else ''; h=eccodes.codes_new_from_message(get(url,headers={'Range':f'bytes={p[1]}-{e}'})); v=eccodes.codes_get_values(h).reshape(361,720); eccodes.codes_release(h)
            ri=np.rint((90-LAT)/.5).astype(int); ci=np.rint((LON%360)/.5).astype(int)%720; return v[np.ix_(ri,ci)]-273.15
    raise KeyError
def nmme():
    for back in range(0,3):
        m=(dt.date.today().replace(day=1)-dt.timedelta(days=28*back)).replace(day=1)
        try: b=get(f'https://ftp.cpc.ncep.noaa.gov/NMME/realtime_anom/ENSMEAN/{m:%Y%m}0800/NMME.tmpsfc.{m:%Y%m}.ENSMEAN.anom.nc')
        except Exception: continue
        x=N.Dataset('m',memory=b); f=np.ma.filled(x['fcst'][:].astype(float),np.nan); tg=x['target'][:]; lat=x['lat'][:]; lon=x['lon'][:]
        ri=np.array([int(np.argmin(abs(lat-v))) for v in LAT]); ci=np.array([int(np.argmin(abs(lon-(v%360)))) for v in LON]); out={}
        last=None; k=0
        for j,t in enumerate(tg):
            y,mm=1960+int(t)//12,int(t)%12+1; a=np.clip(f[j][np.ix_(ri,ci)],-6,6)
            if np.nanmax(np.abs(a))==0 or not np.isfinite(a).any():      # past the models' range: let the last anomaly fade
                if last is None: continue
                k+=1; a=last*.8**k
            else: last=a; k=0
            out[(y,mm)]=a
        y,mm=max(out)
        for k2 in range(1,4):      # a few months past the last target, still fading
            t=y*12+mm-1+k2; out[(t//12,t%12+1)]=last*.8**(k+k2) if last is not None else 0*a
        return m,out
    return None,{}
def enc(c,mask):      # degrees F packed into one byte (0.29 F steps), 255 = land or ice
    F=c*1.8+32; v=np.clip(np.round((F-28)*3.5),0,254); v=np.where(mask|~np.isfinite(F),255,v).astype(np.uint8); return base64.b64encode(v.tobytes()).decode()
def save(key,c,mask,label,src):
    json.dump({'key':key,'label':label,'src':src,'lat0':LAT0,'lon0':LON0,'step':STEP,'nr':NR,'nc':NCOL,'a':enc(c,mask)},open(f'{OUT}/{key}.json','w'),separators=(',',':'))
if __name__=='__main__':
    od,obs,anom=oisst(); mask=~np.isfinite(obs); frames=[]
    P=np.load(GD+'pred_gefs.npz',allow_pickle=True); run=dt.date.fromisoformat(str(P['run'])); tag=f'{od} {run}'
    meta=f'{OUT}/index.json'; old=json.load(open(meta)) if os.path.exists(meta) else {}
    if old.get('tag')==tag+f' {dt.date.today():%Y-%m}' and 'wk34' in old.get('frames',[]) and not os.environ.get('FORCE_SST'): print('sea temperatures already for',tag); sys.exit()
    save('obs',obs,mask,f'Observed {od:%b %-d}','NOAA daily sea surface temperature analysis (OISST)'); frames.append('obs')
    G0=None
    try: G0=gefs_sfc(run,0)
    except Exception as e: print('no GEFS sea temperatures',repr(e)[:100])
    lag=(run-od).days      # the analysis is a day or two old: move it forward with the model's change from that time
    chg={}
    if G0 is not None:
        for d in range(0,29):
            try: chg[d]=gefs_sfc(run,24*d)-G0
            except Exception: break
    def ahead(d): return obs+np.nan_to_num(chg[d]) if d in chg else None
    for i in range(0,8):
        c=ahead(i)
        if c is not None: save(f'day{i}',c,mask,f'{run+dt.timedelta(i):%a %b %-d} forecast','NOAA analysis moved forward with the GEFS model'); frames.append(f'day{i}')
    for k,(a,b) in {'wk1':(0,7),'wk2':(7,14),'wk34':(14,28)}.items():
        ds=[d for d in range(a,b) if d in chg]
        if len(ds)>=(b-a)*.6: save(k,obs+np.nanmean([np.nan_to_num(chg[d]) for d in ds],0),mask,f'{run+dt.timedelta(a):%b %-d} – {run+dt.timedelta(b-1):%b %-d} average','NOAA analysis moved forward with the GEFS model'); frames.append(k)
    mi,NM=nmme(); today=dt.date.today()
    m0=(today.year,today.month)
    if m0 in NM: save('mrest',CLIM[today.month-1]+.5*np.nan_to_num(anom)+.5*NM[m0],mask,f'Rest of {today:%B} average','NOAA analysis and seasonal models (NMME)'); frames.append('mrest')
    for k in range(1,13):
        y,m=(today.year*12+today.month-1+k)//12,(today.year*12+today.month-1+k)%12+1; key=f'{calendar.month_abbr[m]}{y}'
        if (y,m) in NM: save(key,CLIM[m-1]+NM[(y,m)],mask,f'{calendar.month_name[m]} {y} average','NOAA seasonal models (NMME, issued '+f'{mi:%b %Y})' if mi else 'NOAA seasonal models'); frames.append(key)
    for m in range(12):      # the 1991-2020 average for each month (Average Year tab); made once
        if not os.path.exists(f'{OUT}/avg{m}.json'): save(f'avg{m}',CLIM[m],mask,f'Average {calendar.month_name[m+1]} (1991–2020)','NOAA OISST 1991–2020 average')
    json.dump({'tag':tag+f' {today:%Y-%m}','obs':str(od),'run':str(run),'frames':frames},open(meta,'w')); print('sea temperatures',tag,frames)
