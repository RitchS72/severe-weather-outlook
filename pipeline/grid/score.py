# Daily self-check: scores the map's "today" forecast (from the previous build) against SPC's storm reports.
# usage: score.py <previous grid.json> <score_log.json>
import sys, json, base64, csv, io, datetime as dt, numpy as np, urllib.request
prev=json.load(open(sys.argv[1])); logp=sys.argv[2]
try: log=json.load(open(logp))
except Exception: log=[]
cells=np.frombuffer(base64.b64decode(prev['cells']),np.uint16)
ncol=prev['ncol']; lat=prev['lat0']-prev['step']*(cells//ncol); lon=prev['lon0']+prev['step']*(cells%ncol)
day=dt.date.fromisoformat(prev['days'][0])
if day>=dt.date.today(): sys.exit('reports for '+str(day)+' not complete yet; skipping score')
def get(kind):
    u=f"https://www.spc.noaa.gov/climo/reports/{day:%y%m%d}_rpts_filtered_{kind}.csv"
    try: txt=urllib.request.urlopen(u,timeout=60).read().decode('latin-1')
    except Exception: return None
    pts=[]
    for row in csv.reader(io.StringIO(txt)):
        try: pts.append((float(row[5]),float(row[6]),row[1]))
        except Exception: pass
    return pts
def hits(pts,test=lambda x:True):
    y=np.zeros(len(cells))
    for la,lo,m in pts:
        if not test(m): continue
        d=((lat-la)*111)**2+((lon-lo)*111*np.cos(np.radians(la)))**2; y[d<=40*40]=1
    return y
dec=lambda s: np.frombuffer(base64.b64decode(s),np.uint8)/200.0
rep={'torn':get('torn'),'hail':get('hail'),'wind':get('wind')}
if all(v is None for v in rep.values()): sys.exit('no SPC reports yet for '+str(day))
entry={'day':str(day)}
for k,pts in rep.items():
    if pts is None: continue
    y=hits(pts); p=dec(prev['layers']['day0'][k]); src=prev['src']['day0'][k]
    entry[k]={'reports':len(pts),'cells_hit':int(y.sum()),'fc_sum':float(p.sum()),'brier':float(np.mean((p-y)**2)),'src':src}
    if 'normal_day0' in prev: entry[k]['brier_normal']=float(np.mean((dec(prev['normal_day0'][k])-y)**2))
log=[e for e in log if e['day']!=entry['day']]+[entry]; log.sort(key=lambda e:e['day'])
json.dump(log,open(logp,'w'),indent=0)
def summary(log,n=30):
    out={}
    for k in ('torn','hail','wind'):
        E=[e[k] for e in log[-n:] if k in e and 'brier_normal' in e[k]]
        if E:
            b=np.mean([x['brier'] for x in E]); bn=np.mean([x['brier_normal'] for x in E])
            out[k]={'days':len(E),'skill':round(float(1-b/bn),3) if bn>0 else None,'hits':int(sum(x['cells_hit'] for x in E))}
    return out
print(json.dumps(entry)); json.dump(summary(log),open(logp.replace('.json','_summary.json'),'w'))
