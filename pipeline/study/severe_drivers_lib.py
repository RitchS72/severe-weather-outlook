import numpy as np,re,sys,time,warnings,json,os,netCDF4 as nc; warnings.filterwarnings('ignore')
O='/home/claude/study2/'; sys.path[:0]=['/home/claude/grid','/home/claude/gefs']; import gridfeat as G; r_,c_=np.divmod(G.CELLS,G.M5.shape[1]); CL,CO=50-.5*r_,-125+.5*c_; MOn=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
def pad(v): v=np.asarray(v,float)[:924]; return np.concatenate([v,np.full(924-len(v),np.nan)])
def rundev(v):      # monthly series from Jan 1950 -> departure from the 30 years around it, in standard units
    v=pad(v).reshape(77,12); o=np.full_like(v,np.nan)
    for y in range(77): w=[q for q in range(max(0,y-15),min(77,y+16)) if q!=y]; o[y]=v[y]-np.nanmean(v[w],0)
    return (o/np.nanstd(o,0)).ravel()
def sst_idx():
    z=np.load(O+'sst_maps.npz'); A=z['A'].astype(np.float32); la,lo=z['lat'],z['lon']; LA=la[:,None]*np.ones(len(lo)); LO=np.ones(len(la))[:,None]*lo
    def box(s,n,w,e): k=(LA>=s)&(LA<=n)&(LO>=w%360)&(LO<=e%360)&np.isfinite(A[-1]); w_=np.cos(np.radians(LA))*k; return pad(((np.nan_to_num(A)*w_).sum((1,2))/w_.sum())[360:])
    X={'Nino34':box(-5,5,-170,-120),'Gulf':box(20,30,-98,-82),'Caribbean':box(12,20,-86,-62),'Gulf Stream':box(28,40,-80,-60),'Trop N Atl':box(8,20,-60,-20),'N Atl cool spot':box(45,58,-50,-20),'NE Pacific':box(30,50,-155,-125),'SoCal-Baja':box(20,34,-128,-110),'NW Pacific':box(30,45,145,180),'Warm pool':box(-5,15,120,150),'Indian':box(-10,10,50,80)}
    X['Trans-Nino']=box(-10,0,-90,-80)-box(-5,5,160,-150); X['PMM']=box(10,25,-160,-120); return X
def air_idx():
    X={}
    def field(f,v,lev=None):
        d=nc.Dataset('/tmp/ncep_'+f); t0=(1950-1948)*12; la=np.array(d['lat'][:]); lo=np.array(d['lon'][:]); a=d[v]
        if lev: a=a[t0:,int(np.argmin(np.abs(np.array(d['level'][:])-lev)))]
        else: a=a[t0:]
        a=np.ma.filled(a.astype(np.float32),np.nan); LA=la[:,None]*np.ones(len(lo)); LO=np.ones(len(la))[:,None]*lo
        def box(s,n,w,e): w,e=w%360,e%360; k=(LA>=s)&(LA<=n)&((LO>=w)&(LO<=e) if w<=e else (LO>=w)|(LO<=e)); w_=np.cos(np.radians(LA))*k; return pad((a*w_).sum((1,2))/w_.sum())
        return box
    b=field('slp.mon.mean.nc','slp'); X['NPO']=rundev(b(15,27.5,175,-147.5))-rundev(b(55,72.5,180,-140)); X['Aleutian low']=rundev(b(30,65,160,-140)); X['Bermuda high']=rundev(b(25,40,-75,-50)); X['Gulf-Plains flow']=rundev(b(25,35,-85,-75))-rundev(b(30,42,-108,-98)); X['Gt Basin high']=rundev(b(36,44,-118,-108))
    b=field('uwnd.mon.mean.nc','uwnd',250); X['Pacific jet']=rundev(b(27,40,140,-160)); X['E Pacific jet']=rundev(b(25,38,-150,-118)); X['Southern jet']=rundev(b(25,34,-112,-80)); X['Northern jet']=rundev(b(40,50,-110,-75)); X['Jet south shift']=X['Southern jet']-X['Northern jet']
    b=field('hgt.mon.mean.nc','hgt',500); X['West ridge']=rundev(b(35,50,-130,-110)); X['SE ridge']=rundev(b(25,37,-92,-72)); X['Hudson low']=rundev(b(50,65,-90,-65)); X['West trough-SE ridge']=X['SE ridge']-X['West ridge']
    T={}
    for l in open('/tmp/tele.txt'):
        q=re.findall(r'-?\d+\.\d\d|-?\d+\.\d|\b\d+\b',l)
        if re.match(r'^(19|20)\d\d\s+\d+\s',l): v=[float(x) for x in re.findall(r'-?\d+\.\d+',l)]; T[int(l[:4]),int(l.split()[1])]=v
    for n,i in(('WP (NPO aloft)',2),('EA',1),('EP-NP',3),('PNA',4),('NAO',0)):
        s=np.full(924,np.nan)
        for (y,m),v in T.items():
            if 1950<=y<2027: s[(y-1950)*12+m-1]=0. if v[i]<-90 else v[i]
        X[n]=s
    s=np.full(924,np.nan)
    for l in open(O+'drv/ao.txt'):
        q=l.split()
        if len(q)==3 and q[0].isdigit() and 1950<=int(q[0])<2027: s[(int(q[0])-1950)*12+int(q[1])-1]=float(q[2])
    X['AO']=s; return X
M=np.load(O+'monthly_all.npz')
RG={'S Plains':(CO<-94)&(CO>-103.5)&(CL<37),'N Plains':(CO<-96)&(CO>-104)&(CL>=37),'Midwest':(CO>=-96)&(CO<-80.5)&(CL>=37),'Mid-South':(CO>=-94)&(CO<-84.5)&(CL<37),'Southeast':(CO>=-84.5)&(CL<37),'Northeast':(CO>=-80.5)&(CL>=37),'West':CO<=-104}
def land_idx():
    P=M['prcp']; T=(M['tmax']+M['tmin'])/2; a=lambda V,*r:rundev(np.nanmean(V[:,:,np.any([RG[x] for x in r],0)],2).ravel())
    return {'Plains wet ground':a(P,'S Plains','N Plains'),'South wet ground':a(P,'Mid-South','Southeast'),'West wet ground':a(P,'West'),'Plains warm':a(T,'S Plains','N Plains')}
OC,AI,LD=sst_idx(),air_idx(),land_idx(); ALL={**OC,**AI,**LD}; NX=list(ALL); XM=np.stack([ALL[k] for k in NX],1)
SETS={'ENSO':['Nino34'],'Gulf':['Gulf'],'ENSO+Gulf+ground':['Nino34','Trans-Nino','Gulf','Plains wet ground'],'all oceans':list(OC),'pressure and jet':list(AI),'oceans+pressure+jet+ground':NX}
LAM=lambda n:5. if n==1 else 20. if n<6 else 60. if n<15 else 150.
def counts(k):
    V=M[k][:76]; return {**{rn:V[:,:,m].sum(2) for rn,m in RG.items()},'US':V.sum(2)}
def logdep(v,y0=0,k0=.15):      # log ratio to a straight line through the 15 years either side
    o=np.full(len(v),np.nan); fl=max(k0*np.nanmean(v[y0:]),.5)
    for y in range(y0,len(v)):
        j=np.array([q for q in range(max(y0,y-15),min(len(v),y+16)) if q!=y and np.isfinite(v[q])]); b=np.polyval(np.polyfit(j-y,v[j],1),0); o[y]=np.log((v[y]+fl)/(max(b,0)+fl))
    return o
def cvridge(Z,y,lam,gap=2):
    n=len(y); p=np.full(n,np.nan)
    for i in range(n):
        tr=np.abs(np.arange(n)-i)>gap; mu,sd=Z[tr].mean(0),Z[tr].std(0)+1e-9; a=(Z[tr]-mu)/sd; ym=y[tr].mean(); w=np.linalg.solve(a.T@a+lam*np.eye(a.shape[1]),a.T@(y[tr]-ym)); p[i]=((Z[i]-mu)/sd)@w
    return p
def ev(p,y):
    y=y-y.mean(); r=np.corrcoef(p,y)[0,1]; ch=np.mean([np.corrcoef(np.roll(p,s),y)[0,1]<r for s in range(5,len(y)-4)]); return round(float(r),2),round(float(ch),2)
def Zat(m0,lead,ny=76,w=3):      # drivers averaged over the w months ending `lead` months before month m0 of each year
    return np.stack([XM[t-w+1:t+1].mean(0) if (t:=y*12+m0-lead)>=w-1 else np.full(len(NX),np.nan) for y in range(ny)])
