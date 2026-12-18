# How this map did against SPC's outlooks: chance-of-a-report-within-25-miles score (Brier) on finished days, today's and tomorrow's maps
# as they stood each morning. Writes scorecard.json for the page.
import os, sys, json, glob, base64, zlib, numpy as np, datetime as dt
sys.path.insert(0,'/home/claude/grid'); import track
SD=os.environ.get('STATE_DIR','/home/claude/grid')
def dq(s): x=np.frombuffer(zlib.decompress(base64.b64decode(s)),np.uint8)/20.0-9.3; return 1/(1+np.exp(-x))
U=json.load(open(f'{SD}/learned.json')).get('use',{}) if os.path.exists(f'{SD}/learned.json') else {}
def today(k,L,x):      # today's method on a past morning: the saved model odds with the blend now in use (days before it existed are rescored this way)
    m=U.get(f'{k}_{L}'); raw=dq(x[f'raw_{k}_{L}'])
    if not m or any(c not in x for c in m['cols']): return dq(x[f'map_{k}_{L}'])
    z=track.logit(raw)+track.shift(track.design(raw,[dq(x[c]) for c in m['cols']]),np.array(m['b'])); return np.where(raw<1e-4,raw,1/(1+np.exp(-z)))
O={}
for f in glob.glob(f'{SD}/obs_*.json'): O.update(json.load(open(f)))
last=max(O) if O else None; out={'through':last,'types':{}}
for k in('torn','hail','wind'):
    for L in(0,1):
        R=[]
        for d,v in O.items():
            D=dt.date.fromisoformat(d); f=f'{SD}/trk_{D-dt.timedelta(L)}.json'
            if not os.path.exists(f): continue
            x=json.load(open(f))['x']
            if f'spc_{k}_{L}' not in x or f'map_{k}_{L}' not in x: continue
            y=np.zeros(3262); y[v[k][1]]=1; m=today(k,L,x); s=dq(x[f'spc_{k}_{L}']); s=np.where(s<2e-4,0,s)
            R.append((d,((m-y)**2).sum(),((s-y)**2).sum()))
        R.sort()
        for nm,n in(('30',30),('365',365)):
            q=R[-n:]
            if len(q)>=10: a=sum(r[1] for r in q); b=sum(r[2] for r in q); out['types'].setdefault(k,{})[f'{L}_{nm}']=[round(100*(1-a/b),1),len(q)]
json.dump(out,open('/home/claude/grid/scorecard.json','w')); print('scorecard',out)
