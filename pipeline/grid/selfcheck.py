# Monthly self-check: every model layer on days 2-6 and week 2 for tornadoes, hail and wind is saved each morning, scored against the storm
# reports once they are in, and compared with the usual odds. On the 1st of each month, a layer that has lost to the usual over its last
# 120 scored days is switched off (selfcheck.json), and switched back on if it beats the usual again. Days 0-1 have their own learning (track.py).
#   selfcheck.py snap  : after the map is built, save this morning's layers once a day
#   selfcheck.py check : score what can be scored; on the 1st of the month, decide what stays on
import sys, os, json, glob, zlib, base64, numpy as np, datetime as dt
ST=os.environ.get('STATE_DIR','/home/claude/grid')+'/'; GD='/home/claude/grid/'
HZ={'torn':0,'hail':2,'wind':4}; KEYS=[f'day{i}' for i in range(2,7)]+['wk2']; MIN=120
pk=lambda s:base64.b64encode(zlib.compress(base64.b64decode(s),9)).decode()
up=lambda s:np.frombuffer(zlib.decompress(base64.b64decode(s)),np.uint8).astype(np.float32)/200
def snap():
    g=json.load(open(GD+'grid.json')); d0=g['days'][0]; f=f'{ST}lay_{d0}.json'
    if os.path.exists(f): return
    out={'days':g['days'],'win':g['win'],'x':{}}
    for k in KEYS:
        for n in HZ:
            s=g['src'].get(k,{}).get(n)
            if s and s not in('normal','normal_fc') and n in g['layers'].get(k,{}): out['x'][f'{k}|{n}']=[s,pk(g['layers'][k][n])]
    json.dump(out,open(f,'w')); print('self-check: saved',len(out['x']),'layers for',d0)
def check():
    O={}
    for f in sorted(glob.glob(ST+'obs_*.json')): O.update(json.load(open(f)))
    C=np.load(GD+'clim_f16.npz')['clim'].astype(np.float32); R=json.load(open(ST+'selfcheck.json')) if os.path.exists(ST+'selfcheck.json') else {'scores':{},'off':[]}
    for f in sorted(glob.glob(ST+'lay_*.json')):
        L=json.load(open(f)); d0=os.path.basename(f)[4:14]
        for key,(src,s) in L['x'].items():
            k,n=key.split('|'); tag=f'{src}|{key}|{d0}'
            if tag in R['scores']: continue
            dd=[dt.date.fromisoformat(L['days'][int(k[3:])])] if k.startswith('day') else [dt.date.fromisoformat(L['win'][k][0])+dt.timedelta(i) for i in range(7)]
            if not all(str(d) in O for d in dd): continue
            y=np.zeros(C.shape[-1]); [y.__setitem__(O[str(d)][n][1],1) for d in dd]; y=np.minimum(y,1)
            u=1-np.prod(1-np.stack([C[HZ[n],min(d.timetuple().tm_yday,366)] for d in dd]),0); p=up(s)
            R['scores'][tag]=[float(((p-y)**2).sum()),float(((u-y)**2).sum())]
    if dt.date.today().day==1 or not R.get('decided'):
        off=[]; table={}
        for src_key in sorted({t.rsplit('|',1)[0] for t in R['scores']}):
            v=sorted((t.rsplit('|',1)[1],e) for t,e in R['scores'].items() if t.rsplit('|',1)[0]==src_key)[-MIN:]
            if len(v)<MIN: continue
            a=sum(e[0] for _,e in v); b=sum(e[1] for _,e in v); table[src_key]=round(100*(1-a/max(b,1e-9)),2)
            if a>b: off.append(src_key)
        R['off']=off; R['table']=table; R['decided']=str(dt.date.today()); print('self-check: % better than the usual over the last',MIN,'scored days:',table,'| switched off:',off or 'none')
    json.dump(R,open(ST+'selfcheck.json','w')); json.dump({'off':R['off'],'table':R.get('table',{}),'decided':R.get('decided')},open(GD+'selfcheck_off.json','w'))
if __name__=='__main__': {'snap':snap,'check':check}[sys.argv[1]]()
