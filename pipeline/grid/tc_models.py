# Every active tropical system in the Atlantic, Gulf, Caribbean and eastern/central Pacific: current position, winds, pressure and
# movement, plus the NHC forecast and hurricane model tracks, from NHC's public guidance files (ATCF a-decks) -> tcm.json
# near = closest approach in miles to the lower 48 of the storm or any of its tracks; the map flags storms within 750 miles.
import sys, re, gzip, json, datetime as dt, numpy as np, requests
sys.path[:0]=['/home/claude/gefs','/home/claude/grid']; import gridfeat as G
BASE='https://ftp.nhc.noaa.gov/atcf/aid_public/'; OUT='/home/claude/grid/tcm.json'
MODELS=['OFCL','TVCN','HFSA','HFSB','HWRF','HMON','AVNO','GDMN']
# app blend = average of the NHC forecast, Google DeepMind (GDMI) and NHC's corrected consensus (HCCA). Chosen on 2025 storms, tested on 2026 storms:
# track errors 6% and wind errors 9% smaller than NHC's alone. MISS = miles that held 2 of 3 Atlantic forecasts, 2025-2026.
PARTS=['OFCL','GDMI','HCCA']; MISS={12:23,24:35,36:47,48:54,60:74,72:96,96:122,120:189}
r,c=np.divmod(G.CELLS,G.M5.shape[1]); LA,LO=np.radians(G.LAT[r]),np.radians(G.LON[c])
def miles(la,lo):      # distance to the nearest map cell
    a,o=np.radians(la),np.radians(lo); return float((2*3958.8*np.arcsin(np.sqrt(np.sin((LA-a)/2)**2+np.cos(a)*np.cos(LA)*np.sin((LO-o)/2)**2))).min())
def ll(s): v=int(s[:-1])/10; return -v if s[-1] in 'SW' else v
T=lambda s: dt.datetime.strptime(s,'%Y%m%d%H')
def storm(text,now):
    """One storm's newest guidance as it stood at `now`."""
    R={}; name=''; cur=None
    for l in text.splitlines():
        p=[x.strip() for x in l.split(',')]
        try: run=T(p[2]); tau=int(p[5]); la,lo=ll(p[6]),ll(p[7]); w=int(p[8] or 0); mb=int(p[9] or 0); mb=mb if 850<mb<1050 else 0
        except (ValueError,IndexError): continue
        if run>now or (la==0 and lo==0): continue
        if p[4]=='CARQ' and tau==0 and (cur is None or run>=cur[0]):
            cur=(run,la,lo,w,p[10] if len(p)>10 else '',mb or (cur[5] if cur and cur[0]==run else 0),*((int(p[25]),int(p[26])) if len(p)>26 and p[25].isdigit() and p[26].isdigit() else (0,0))); name=p[27] if len(p)>27 and p[27] else name
        if p[4] in MODELS or p[4] in PARTS: R.setdefault(p[4],{}).setdefault(run,{})[tau]=(la,lo,w,mb)
    if cur is None or (now-cur[0]).total_seconds()>15*3600: return None
    M=[]; near=miles(cur[1],cur[2])
    for k in sorted({r for m in PARTS for r in R.get(m,{}) if 0<=(cur[0]-r).total_seconds()<=12*3600},reverse=True):
        P=[]
        for t in MISS:
            q=[R[m][k][t] for m in PARTS if t in R.get(m,{}).get(k,{})]
            if len(q)<2: continue
            lo=[x[1]-360*(x[1]>0) for x in q]; w=[x[2] for x in q if x[2]>0]; P.append([int((k+dt.timedelta(hours=t)-dt.datetime(1970,1,1)).total_seconds()//3600),round(float(np.mean([x[0] for x in q])),1),round(float(np.mean(lo)),1),round(float(np.mean(w))) if w else 0,0,MISS[t]])
        if len(P)>=2 and P[-1][0]-P[0][0]>=12:
            t0=int((cur[0]-dt.datetime(1970,1,1)).total_seconds()//3600); P=[[t0,cur[1],round(cur[2],1),cur[3],0,0]]+[x for x in P if x[0]>t0]
            near=min([near]+[miles(x[1],x[2]) for x in P]); M.append({'m':'BLND','run':k.strftime('%Y-%m-%dT%H:00Z'),'p':P}); break
    for m in MODELS:
        runs=[k for k,v in R.get(m,{}).items() if 0<=(cur[0]-k).total_seconds()<=12*3600 or k>cur[0]]
        runs=[k for k in runs if max(R[m][k])>=24]
        if not runs: continue
        k=max(runs); P=[[int((k+dt.timedelta(hours=t)-dt.datetime(1970,1,1)).total_seconds()//3600),round(a,1),round(o,1),w,mb] for t,(a,o,w,mb) in sorted(R[m][k].items()) if t<=126 and k+dt.timedelta(hours=t)>=cur[0]]
        if len(P)<2: continue
        near=min([near]+[miles(a,o) for _,a,o,_,_ in P]); M.append({'m':m,'run':k.strftime('%Y-%m-%dT%H:00Z'),'p':P})
    M.sort(key=lambda m:{'OFCL':0,'BLND':1}.get(m['m'],2))      # the official forecast always comes first
    return {'name':name,'type':cur[4],'lat':cur[1],'lon':cur[2],'kt':cur[3],'mb':cur[5],'dir':cur[6],'spd':cur[7],'at':cur[0].strftime('%Y-%m-%dT%H:00Z'),'models':M,'near':round(near)}
def run(now=None):
    now=now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None); t=requests.get(BASE,timeout=40).text; out=[]
    for b,n,y,mod in re.findall(r'href="a(al|ep|cp)(\d\d)(\d{4})\.dat\.gz".*?(\d{4}-\d\d-\d\d \d\d:\d\d)',t):
        if int(n)<90 and 50<=int(n) or (now-dt.datetime.strptime(mod,'%Y-%m-%d %H:%M')).total_seconds()>18*3600: continue
        s=storm(gzip.decompress(requests.get(f'{BASE}a{b}{n}{y}.dat.gz',timeout=60).content).decode('latin-1'),now)
        if s: s['id']=f"{n}{dict(al='L',ep='E',cp='C')[b]}"; s['atcf']=f'{b}{n}{y}'; out.append(s)
    # the newest public advisory can be fresher than the model file
    try:
        for a in requests.get('https://www.nhc.noaa.gov/CurrentStorms.json',timeout=30).json()['activeStorms']:
            s=next((x for x in out if x['atcf']==a['id'].lower()),None); at=dt.datetime.fromisoformat(a['lastUpdate'].replace('Z','+00:00')).replace(tzinfo=None)
            if s and at>=T(re.sub(r'\D','',s['at'])[:10]):
                s.update(name=a['name'].upper(),type=a['classification'],lat=float(a['latitudeNumeric']),lon=float(a['longitudeNumeric']),kt=int(a['intensity']),mb=int(a['pressure'] or 0) or s['mb'],at=at.strftime('%Y-%m-%dT%H:00Z'))
                if a.get('movementSpeed') not in (None,''): s.update(dir=int(a['movementDir'] or 0),spd=int(a['movementSpeed']))
    except Exception as e: print('advisory details skipped',repr(e))
    return out
if __name__=='__main__':
    try: S=run()
    except Exception as e: S=[]; print('hurricane models skipped',e)      # never show old tracks
    json.dump(S,open(OUT,'w'),separators=(',',':')); print('hurricane models:',[(s['id'],s['name'],[m['m'] for m in s['models']]) for s in S] or 'no active storms')
