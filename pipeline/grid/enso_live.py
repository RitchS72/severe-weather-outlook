# Latest Nino 3.4 (CPC detrended monthly anomaly) and the tested forecast of next hurricane season's El Nino / La Nina state -> enso_now.json
import requests, json, numpy as np, datetime as dt
t=requests.get('https://www.cpc.ncep.noaa.gov/data/indices/detrend.nino34.ascii.txt',timeout=60).text.split('\n')[1:]
rows=[l.split() for l in t if len(l.split())==5]; S={(int(r[0]),int(r[1])):float(r[4]) for r in rows}
last=rows[-3:]; x=float(np.mean([float(r[4]) for r in last]))
out={'nino34_3mo':round(x,2),'months':[f'{r[0]}-{int(r[1]):02d}' for r in last]}
today=dt.date.today(); im=today.month
def back(k):
    y,m=today.year,today.month-k
    while m<=0: m+=12; y-=1
    return S.get((y,m),np.nan)
a=np.nanmean([back(k) for k in (1,2,3)]); b=np.nanmean([back(k) for k in (7,8,9)])
M=json.load(open('/home/claude/grid/enso_fc_models.json'))[str(im)]
f=np.clip(np.array([a,a-b,max(a-1.5,0)]),M['lo'],M['hi'])
z=np.array(M['coef'])@((f-np.array(M['mu']))/np.array(M['sd']))+np.array(M['b']); p=np.exp(z-z.max()); p/=p.sum()
season=today.year+(1 if im>=12 else 0) if im>=12 or im<=7 else None
out['forecast']={'season':season,'lanina':round(float(p[0]),2),'neutral':round(float(p[1]),2),'elnino':round(float(p[2]),2),
                 'use':bool(season is not None and M['landfall_bss']>0),'enso_rpss':M['enso_rpss']}
json.dump(out,open('/home/claude/grid/enso_now.json','w')); print('enso',out)
