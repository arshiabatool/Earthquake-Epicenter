import pandas as pd, numpy as np, glob, json, warnings
warnings.filterwarnings('ignore')
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit
import libpysal
from libpysal.weights import lat2W, KNN
import esda
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
OUT='/home/claude/outputs'; R={}
np.random.seed(42)
# ---------- 1. data ----------
fs=sorted(glob.glob('/mnt/user-data/uploads/*eq*.csv'))
raw=pd.concat([pd.read_csv(f) for f in fs],ignore_index=True)
R['n_downloaded']=len(raw)
df=raw.drop_duplicates('id'); R['n_after_dedupe']=len(df)
df=df[(df.type=='earthquake')&(df.mag>=4.0)].copy()
df['time']=pd.to_datetime(df.time,utc=True)
df=df.sort_values('time').reset_index(drop=True)
tr=Transformer.from_crs(4326,32642,always_xy=True)
df['x'],df['y']=[a/1000 for a in tr.transform(df.longitude.values,df.latitude.values)]
df['depth_class']=np.where(df.depth<=70,'shallow','deep')
df['year']=df.time.dt.year
R['n_events']=len(df); R['n_shallow']=int((df.depth<=70).sum()); R['n_deep']=int((df.depth>70).sum())
R['magtype_share_mb']=float((df.magType.str.lower()=='mb').mean())
# ---------- completeness ----------
def mc_maxc(m):
    b=np.round(np.arange(3.95,8.0,0.1),2); h,_=np.histogram(m,bins=np.append(b,b[-1]+0.1)-0.05+0.05)
    cents=np.round(np.arange(4.0,7.9,0.1),2)
    h,_=np.histogram(m,bins=np.append(cents-0.05,cents[-1]+0.05))
    return cents[np.argmax(h)]+0.2, cents, h
mc,cents,h=mc_maxc(df.mag.values); R['Mc_all']=float(round(mc,2))
R['Mc_blocks']={}
for a,b in [(2000,2009),(2010,2017),(2018,2025)]:
    s=df[(df.year>=a)&(df.year<=b)].mag.values; R['Mc_blocks'][f'{a}-{b}']=float(round(mc_maxc(s)[0],2))
sel=df.mag>=mc; R['b_value']=float(np.log10(np.e)/(df.mag[sel].mean()-(mc-0.05))); R['n_above_Mc']=int(sel.sum())
# ---------- declustering GK74 ----------
def gk(df, fore=0.5):
    t=(df.time.astype('int64')/8.64e10).values; m=df.mag.values; X=df[['x','y']].values
    flag=np.zeros(len(df),bool); order=np.argsort(-m,kind='stable')
    for i in order:
        if flag[i]: continue
        M=m[i]; D=10**(0.1238*M+0.983); T=10**(0.032*M+2.7389) if M>=6.5 else 10**(0.5409*M-0.547)
        dt=t-t[i]; inw=(dt>=-fore*T)&(dt<=T)&(m<=M)
        inw&=(np.hypot(X[:,0]-X[i,0],X[:,1]-X[i,1])<=D); inw[i]=False
        flag|=inw&(~flag)  # smaller events flagged; equal-mag handled by order
    return ~flag
df['mainshock']=gk(df); R['n_mainshocks']=int(df.mainshock.sum()); R['pct_removed']=float(100*(1-df.mainshock.mean()))
R['n_ms_shallow']=int((df.mainshock&(df.depth<=70)).sum()); R['n_ms_deep']=int((df.mainshock&(df.depth>70)).sum())
df.drop(columns=['x','y']).assign(x_utm42n_km=df.x,y_utm42n_km=df.y).to_csv(f'{OUT}/cleaned_catalogue.csv',index=False)
# ---------- grid ----------
def make_grid(step):
    lon_e=np.arange(60,78+1e-9,step); lat_e=np.arange(23,38+1e-9,step)
    nc,nr=len(lon_e)-1,len(lat_e)-1
    lonc=(lon_e[:-1]+lon_e[1:])/2; latc=(lat_e[:-1]+lat_e[1:])/2
    LON,LAT=np.meshgrid(lonc,latc)
    cx,cy=[a/1000 for a in tr.transform(LON.ravel(),LAT.ravel())]
    return dict(step=step,lon_e=lon_e,lat_e=lat_e,nr=nr,nc=nc,LON=LON,LAT=LAT,cx=cx,cy=cy)
def bin_events(g,d):
    j=np.clip(((d.longitude.values-60)/g['step']).astype(int),0,g['nc']-1)
    i=np.clip(((d.latitude.values-23)/g['step']).astype(int),0,g['nr']-1)
    idx=i*g['nc']+j; n=g['nr']*g['nc']
    cnt=np.bincount(idx,minlength=n).astype(float)
    s=np.bincount(idx,weights=d.mag.values,minlength=n)
    mm=np.where(cnt>0,s/np.maximum(cnt,1),np.nan); return cnt,mm
G5=make_grid(0.5); G10=make_grid(1.0)
def W_queen(g): w=lat2W(g['nr'],g['nc'],rook=False); w.transform='r'; return w
def W_knn(g,k=8): w=KNN.from_array(np.c_[g['cx'],g['cy']],k=k); w.transform='r'; return w
def moran_geary(y,w,perm=999):
    mi=esda.Moran(y,w,permutations=perm); gc=esda.Geary(y,w,permutations=perm)
    return dict(I=float(mi.I),EI=float(mi.EI),z_I=float(mi.z_sim),p_I=float(mi.p_sim),C=float(gc.C),z_C=float(gc.z_sim),p_C=float(gc.p_sim))
# ---------- scenarios ----------
S={'All events (raw)':df,
   'Shallow <=70 km (raw)':df[df.depth<=70],
   'Shallow <=70 km (declustered)':df[(df.depth<=70)&df.mainshock],
   'Deep >70 km (raw)':df[df.depth>70],
   'Deep >70 km (declustered)':df[(df.depth>70)&df.mainshock],
   'All events (declustered)':df[df.mainshock]}
wq=W_queen(G5); wk=W_knn(G5)
rows=[]; cnts={}
for name,d in S.items():
    cnt,mm=bin_events(G5,d); cnts[name]=(cnt,mm)
    r=moran_geary(cnt,wq); r2=moran_geary(cnt,wk)
    rows.append(dict(Scenario=name,Events=len(d),Cells_with_events=int((cnt>0).sum()),
      Moran_I_queen=r['I'],z_queen=r['z_I'],p_queen=r['p_I'],Geary_C_queen=r['C'],zC_queen=r['z_C'],pC_queen=r['p_C'],
      Moran_I_knn8=r2['I'],z_knn8=r2['z_I'],p_knn8=r2['p_I'],Geary_C_knn8=r2['C'],zC_knn8=r2['z_C'],pC_knn8=r2['p_C']))
T_global=pd.DataFrame(rows); T_global.to_csv(f'{OUT}/table_global_moran_geary_count.csv',index=False)
# mean magnitude autocorrelation (cells >=3 events)
rows=[]
for name,d in S.items():
    cnt,mm=cnts[name]; ok=(cnt>=3)
    if ok.sum()<20: continue
    pts=np.c_[G5['cx'][ok],G5['cy'][ok]]; w=KNN.from_array(pts,k=8); w.transform='r'
    r=moran_geary(mm[ok],w); rows.append(dict(Scenario=name,Cells_used=int(ok.sum()),Moran_I=r['I'],z=r['z_I'],p=r['p_I'],Geary_C=r['C'],zC=r['z_C'],pC=r['p_C']))
T_mag=pd.DataFrame(rows); T_mag.to_csv(f'{OUT}/table_global_moran_geary_meanmag.csv',index=False)
# ---------- point patterns ----------
R_earth=6371.0; area=R_earth**2*np.radians(18)*(np.sin(np.radians(38))-np.sin(np.radians(23)))
R['study_area_km2']=float(area)
def sim_pts(n):
    lon=np.random.uniform(60,78,n); lat=np.degrees(np.arcsin(np.random.uniform(np.sin(np.radians(23)),np.sin(np.radians(38)),n)))
    x,y=tr.transform(lon,lat); return np.c_[x,y]/1000
def ann(P): t=cKDTree(P); d,_=t.query(P,k=2); return d[:,1].mean()
radii=np.arange(10,401,10)
def kfun(P,rs):
    t=cKDTree(P); n=len(P); c=t.count_neighbors(t,rs)-n; return c*area/(n*(n-1))
def ripley(P,nsim=99):
    n=len(P); K=kfun(P,radii); L=np.sqrt(K/np.pi)-radii
    sims=np.array([np.sqrt(kfun(sim_pts(n),radii)/np.pi)-radii for _ in range(nsim)])
    return L,sims.min(0),sims.max(0)
pp_rows=[]; ripley_res={}
for name in ['Shallow <=70 km (declustered)','Deep >70 km (declustered)','All events (raw)']:
    d=S[name]; P=d[['x','y']].values; n=len(P)
    a_obs=ann(P); a_exp=0.5/np.sqrt(n/area); se=0.26136/np.sqrt(n**2/area)
    sims=np.array([ann(sim_pts(n)) for _ in range(99)])
    pp_rows.append(dict(Scenario=name,n=n,ANN_obs_km=a_obs,ANN_expected_km=a_exp,NN_ratio=a_obs/a_exp,z=(a_obs-a_exp)/se,
                        MC_sim_min=sims.min(),MC_sim_max=sims.max()))
    ripley_res[name]=ripley(P)
T_pp=pd.DataFrame(pp_rows); T_pp.to_csv(f'{OUT}/table_point_pattern.csv',index=False)
# ---------- LISA / Gi* ----------
def lisa_gi(cnt,w_q,perm=999,seed=1):
    wb=lat2W(G5['nr'],G5['nc'],rook=False); wb.transform='B'
    lm=esda.Moran_Local(cnt,w_q,permutations=perm,seed=seed)
    gi=esda.G_Local(cnt,wb,star=True,permutations=perm,seed=seed)
    cl=np.zeros(len(cnt),int); sig=lm.p_sim<0.05; cl[sig]=lm.q[sig]  # 1 HH 2 LH 3 LL 4 HL
    return lm,gi,cl
res_main={}
for name in ['Shallow <=70 km (declustered)','Deep >70 km (declustered)','All events (declustered)']:
    cnt=cnts[name][0]; lm,gi,cl=lisa_gi(cnt,wq); 
    # exclude cells with zero events from "hot" classification noise: keep but Gi* needs p
    hot=(gi.Zs>0)&(gi.p_sim<0.05); cold=(gi.Zs<0)&(gi.p_sim<0.05)
    res_main[name]=dict(lm=lm,gi=gi,cl=cl,hot=hot,cold=cold)
    R[f'lisa_{name}']={'HH':int((cl==1).sum()),'LH':int((cl==2).sum()),'LL':int((cl==3).sum()),'HL':int((cl==4).sum()),
                       'GiHot':int(hot.sum()),'GiCold':int(cold.sum())}
# ---------- sensitivity ----------
sens=[]
d=S['Shallow <=70 km (declustered)']
for gname,g in [('0.5 deg',G5),('1.0 deg',G10)]:
    cnt,_=bin_events(g,d)
    for wname,w in [('Queen',W_queen(g)),('kNN-8',W_knn(g))]:
        r=moran_geary(cnt,w,499); sens.append(dict(Variant='Shallow declustered, M>=4.0',Grid=gname,Weights=wname,Moran_I=r['I'],z=r['z_I'],p=r['p_I'],Geary_C=r['C'],pC=r['p_C']))
dm=d[d.mag>=mc]
for gname,g in [('0.5 deg',G5),('1.0 deg',G10)]:
    cnt,_=bin_events(g,dm)
    for wname,w in [('Queen',W_queen(g)),('kNN-8',W_knn(g))]:
        r=moran_geary(cnt,w,499); sens.append(dict(Variant=f'Shallow declustered, M>={mc:.1f} (Mc)',Grid=gname,Weights=wname,Moran_I=r['I'],z=r['z_I'],p=r['p_I'],Geary_C=r['C'],pC=r['p_C']))
T_sens=pd.DataFrame(sens); T_sens.to_csv(f'{OUT}/table_sensitivity.csv',index=False)
# ---------- variograms ----------
def empirical(P,z,maxlag=500,nl=20):
    t=cKDTree(P); pr=t.query_pairs(maxlag,output_type='ndarray'); dd=np.hypot(*(P[pr[:,0]]-P[pr[:,1]]).T); gam=0.5*(z[pr[:,0]]-z[pr[:,1]])**2
    e=np.linspace(0,maxlag,nl+1); b=np.digitize(dd,e)-1; h=[];g=[];n=[]
    for k in range(nl):
        m=b==k
        if m.sum()>20: h.append(dd[m].mean()); g.append(gam[m].mean()); n.append(m.sum())
    return np.array(h),np.array(g),np.array(n)
def sph(h,n0,s,r): return np.where(h<r,n0+s*(1.5*h/r-0.5*(h/r)**3),n0+s)
def expo(h,n0,s,r): return n0+s*(1-np.exp(-3*h/r))
def gaus(h,n0,s,r): return n0+s*(1-np.exp(-3*(h/r)**2))
MODELS={'Spherical':sph,'Exponential':expo,'Gaussian':gaus}
def fit_vario(h,g,n):
    best=None; out={}
    for nm,f in MODELS.items():
        try:
            p,_=curve_fit(f,h,g,p0=[g.min()*0.5,g.max()-g.min()*0.5,h.max()/2],bounds=([0,1e-9,5],[g.max()*2,g.max()*3,3000]),sigma=1/np.sqrt(n),maxfev=20000)
            rm=np.sqrt(np.average((f(h,*p)-g)**2,weights=n)); out[nm]=dict(nugget=p[0],psill=p[1],sill=p[0]+p[1],range_km=p[2],wRMSE=rm,p=p)
        except Exception as e: out[nm]=None
    ok={k:v for k,v in out.items() if v}; bn=min(ok,key=lambda k:ok[k]['wRMSE']); return bn,out
vario={}
dsh=S['Shallow <=70 km (declustered)']; dall=S['All events (declustered)']
sub=lambda d,n=3500: d.sample(min(n,len(d)),random_state=1)
s1=sub(dsh); h,g,n=empirical(s1[['x','y']].values,s1.mag.values); vario['Magnitude (shallow events)']=(h,g,n)+fit_vario(h,g,n)
s2=sub(dall); h,g,n=empirical(s2[['x','y']].values,s2.depth.values,nl=20); vario['Depth (all events)']=(h,g,n)+fit_vario(h,g,n)
cnt,mm=cnts['Shallow <=70 km (declustered)']; ok=cnt>=3; R['kriging_cells']=int(ok.sum())
if ok.sum()<40:
    cnt,mm=cnts['All events (declustered)']; ok=cnt>=3; R['kriging_source']='all declustered'
else: R['kriging_source']='shallow declustered'
Pk=np.c_[G5['cx'][ok],G5['cy'][ok]]; zk=mm[ok]; R['kriging_cells']=int(ok.sum())
h,g,n=empirical(Pk,zk,maxlag=500,nl=12); vario['Mean magnitude per cell']=(h,g,n)+fit_vario(h,g,n)
rows=[]
for k,(h,g,n,bn,out) in vario.items():
    for nm,v in out.items():
        if v: rows.append(dict(Variable=k,Model=nm,Best=(nm==bn),Nugget=v['nugget'],PartialSill=v['psill'],Sill=v['sill'],Range_km=v['range_km'],wRMSE=v['wRMSE']))
T_vario=pd.DataFrame(rows); T_vario.to_csv(f'{OUT}/table_semivariogram_models.csv',index=False)
# ordinary kriging (own implementation)
bn=vario['Mean magnitude per cell'][3]; vp=vario['Mean magnitude per cell'][4][bn]; vf=MODELS[bn]; vpar=vp['p']
def gam(d): return np.where(d>0,vf(d,*vpar),0.0)
def ok_predict(P,z,Q,k=16,exclude_self=False):
    t=cKDTree(P); pred=np.zeros(len(Q)); var=np.zeros(len(Q))
    kk=min(k+(1 if exclude_self else 0),len(P)); dq,iq=t.query(Q,k=kk)
    for a in range(len(Q)):
        ix=iq[a]; dd=dq[a]
        if exclude_self: ix=ix[1:]; dd=dd[1:]
        Pn=P[ix]; m=len(ix); D=np.hypot(Pn[:,None,0]-Pn[None,:,0],Pn[:,None,1]-Pn[None,:,1])
        A=np.ones((m+1,m+1)); A[:m,:m]=gam(D); A[m,m]=0
        b=np.ones(m+1); b[:m]=gam(dd); sol=np.linalg.solve(A+np.eye(m+1)*1e-9,b)
        pred[a]=sol[:m]@z[ix]; var[a]=sol@b
    return pred,var
loo,_=ok_predict(Pk,zk,Pk,exclude_self=True)
R['krig_cv_rmse']=float(np.sqrt(np.mean((loo-zk)**2))); R['krig_cv_baseline_sd']=float(zk.std()); R['krig_cv_r']=float(np.corrcoef(loo,zk)[0,1])
R['krig_cv_mean_error']=float(np.mean(loo-zk)); R['krig_model']=bn
g2=make_grid(0.25); Q=np.c_[g2['cx'],g2['cy']]; dmin,_=cKDTree(Pk).query(Q); kp,kv=ok_predict(Pk,zk,Q)
kp=np.where(dmin<=100,kp,np.nan)
# ---------- regression ----------
past=df[df.year<=2012]; fut=df[df.year>=2013]
ps=past[(past.depth<=70)&past.mainshock]; pdp=past[(past.depth>70)&past.mainshock]; fs_=fut[(fut.depth<=70)&fut.mainshock]
cps,mps=bin_events(G5,ps); cpd,mpd=bin_events(G5,pdp); y,_=bin_events(G5,fs_)
# max mag / mean depth of past (all declustered)
pa=past[past.mainshock]; j=np.clip(((pa.longitude.values-60)/.5).astype(int),0,G5['nc']-1); i=np.clip(((pa.latitude.values-23)/.5).astype(int),0,G5['nr']-1); idx=i*G5['nc']+j
maxm=np.zeros(G5['nr']*G5['nc']); np.maximum.at(maxm,idx,pa.mag.values)
sd=np.bincount(idx,weights=pa.depth.values,minlength=len(maxm)); nn=np.bincount(idx,minlength=len(maxm)); meand=np.where(nn>0,sd/np.maximum(nn,1),np.nan)
meand=np.where(np.isnan(meand),np.nanmean(meand),meand)
nbr=np.array([np.mean([cps[k] for k in wq.neighbors[c]]) for c in range(len(cps))])
C=np.c_[G5['cx'],G5['cy']]; tC=cKDTree(C)
core_thr=np.percentile(cps[cps>0],90); core=cps>=core_thr; R['core_threshold']=float(core_thr); R['n_core_cells']=int(core.sum())
dcore,_=cKDTree(C[core]).query(C)
nest=np.argmax(cpd); dnest=np.hypot(C[:,0]-C[nest,0],C[:,1]-C[nest,1]); R['nest_cell_lonlat']=[float(G5['LON'].ravel()[nest]),float(G5['LAT'].ravel()[nest])]
X=pd.DataFrame(dict(past_shallow_count=cps,past_deep_count=cpd,nbr_past_shallow=nbr,past_max_mag=maxm,past_mean_depth=meand,dist_core_km=dcore,dist_deep_nest_km=dnest))
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
import statsmodels.api as sm
Xc=sm.add_constant(X); VIF=pd.DataFrame({'Predictor':X.columns,'VIF':[vif(Xc.values,i+1) for i in range(X.shape[1])]}); VIF.to_csv(f'{OUT}/table_vif.csv',index=False)
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.inspection import permutation_importance
blk=(np.floor((G5['LAT'].ravel()-23)/4)*10+np.floor((G5['LON'].ravel()-60)/4)).astype(int)
def cv_eval(model_fn,Xv,yv,splitter,groups=None):
    oof=np.zeros(len(yv)); imps=[]
    for tr_i,te_i in splitter.split(Xv,yv,groups):
        m=model_fn(); m.fit(Xv.iloc[tr_i],yv[tr_i]); oof[te_i]=m.predict(Xv.iloc[te_i])
        if isinstance(m,RandomForestRegressor):
            pi=permutation_importance(m,Xv.iloc[te_i],yv[te_i],n_repeats=10,random_state=0,scoring='neg_root_mean_squared_error'); imps.append(pi.importances_mean)
    return oof,(np.mean(imps,0) if imps else None)
rf=lambda: RandomForestRegressor(n_estimators=500,min_samples_leaf=2,random_state=42,n_jobs=2)
ols=lambda: LinearRegression()
gk5=GroupKFold(n_splits=5)
oof_ols,_=cv_eval(ols,X,y,gk5,blk); oof_rf,imp=cv_eval(rf,X,y,gk5,blk)
oof_rf_rand,_=cv_eval(rf,X,y,KFold(5,shuffle=True,random_state=0)); oof_ols_rand,_=cv_eval(ols,X,y,KFold(5,shuffle=True,random_state=0))
persist=cps.copy()  # naive: future count = past count (same 13-yr length)
def met(p): return dict(RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),R2=float(r2_score(y,p)))
Tm=pd.DataFrame({'OLS (spatial block CV)':met(oof_ols),'Random Forest (spatial block CV)':met(oof_rf),'OLS (random CV, optimistic)':met(oof_ols_rand),
                 'Random Forest (random CV, optimistic)':met(oof_rf_rand),'Naive persistence (future = past)':met(persist)}).T
Tm['Moran_I_residuals']=[esda.Moran(y-p,wq,permutations=999).I for p in [oof_ols,oof_rf,oof_ols_rand,oof_rf_rand,persist]]
Tm['p_resid']=[esda.Moran(y-p,wq,permutations=999).p_sim for p in [oof_ols,oof_rf,oof_ols_rand,oof_rf_rand,persist]]
Tm.to_csv(f'{OUT}/table_model_comparison.csv'); 
ols_full=sm.OLS(y,Xc).fit(); co=pd.DataFrame({'coef':ols_full.params,'t':ols_full.tvalues,'p':ols_full.pvalues}); co.to_csv(f'{OUT}/table_ols_coefficients.csv')
R['ols_in_sample_R2']=float(ols_full.rsquared); R['ols_in_sample_resid_moran']=float(esda.Moran(ols_full.resid,wq,permutations=999).I)
R['n_target_events']=int(y.sum()); R['frac_zero_cells']=float((y==0).mean())
PI=pd.DataFrame({'Predictor':X.columns,'Permutation_importance_RMSE_increase':imp}).sort_values('Permutation_importance_RMSE_increase',ascending=False); PI.to_csv(f'{OUT}/table_rf_importance.csv',index=False)
# ---------- save cell table + geojson ----------
cell=pd.DataFrame(dict(cell_id=np.arange(len(cps)),lon=G5['LON'].ravel(),lat=G5['LAT'].ravel()))
for k,(c,_) in cnts.items(): cell['n_'+k.split(' (')[0].replace(' ','_').replace('<=','le').replace('>','gt')+('_dc' if 'declust' in k else '_raw')]=c
rm=res_main['Shallow <=70 km (declustered)']; cell['lisa_shallow_dc']=rm['cl']; cell['gi_z_shallow_dc']=rm['gi'].Zs; cell['gi_p_shallow_dc']=rm['gi'].p_sim
rd=res_main['Deep >70 km (declustered)']; cell['lisa_deep_dc']=rd['cl']; cell['gi_z_deep_dc']=rd['gi'].Zs
cell['future_shallow_2013_25']=y; cell['rf_pred_blockcv']=oof_rf; cell['ols_pred_blockcv']=oof_ols
cell.to_csv(f'{OUT}/grid_cells_results.csv',index=False)
feats=[]
for _,r in cell.iterrows():
    x0,y0=r.lon-.25,r.lat-.25; pr={k:(None if (isinstance(v,float) and np.isnan(v)) else (float(v) if not isinstance(v,(int,np.integer)) else int(v))) for k,v in r.items()}
    feats.append(dict(type='Feature',properties=pr,geometry=dict(type='Polygon',coordinates=[[[x0,y0],[x0+.5,y0],[x0+.5,y0+.5],[x0,y0+.5],[x0,y0]]])))
json.dump(dict(type='FeatureCollection',features=feats),open(f'{OUT}/grid_cells_results.geojson','w'))
import pickle
pickle.dump(dict(R=R,T_global=T_global,T_mag=T_mag,T_pp=T_pp,T_sens=T_sens,T_vario=T_vario,VIF=VIF,Tm=Tm,co=co,PI=PI,mc=mc),open('res.pkl','wb'))
# stash arrays for plotting
np.savez('arr.npz',cents=cents,h=h,kp=kp,g2lon=g2['LON'],g2lat=g2['LAT'],y=y,oof_rf=oof_rf,oof_ols=oof_ols,cps=cps)
pickle.dump(dict(ripley=ripley_res,vario={k:v for k,v in vario.items()},res_main={k:dict(cl=v['cl'],Zs=v['gi'].Zs,p=v['gi'].p_sim,Is=v['lm'].Is,z=v['lm'].z_sim) for k,v in res_main.items()},
  cnts=cnts,zk=zk,loo=loo,Pk=Pk,ok=ok),open('plotdata.pkl','wb'))
json.dump(R,open(f'{OUT}/results_summary.json','w'),indent=1,default=float)
print(json.dumps(R,indent=1,default=float))
for t in ['T_global','T_mag','T_pp','T_sens','T_vario','VIF','Tm','co','PI']: print('\n',t); print(globals()[t].round(4).to_string())
