import pickle, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import Patch
from libpysal.weights import lat2W
OUT='/home/claude/outputs'; FIG=OUT+'/figures'; import os; os.makedirs(FIG,exist_ok=True)
P=pickle.load(open('res.pkl','rb')); D=pickle.load(open('plotdata.pkl','rb')); A=np.load('arr.npz'); R=P['R']
df=pd.read_csv(OUT+'/cleaned_catalogue.csv'); df['time']=pd.to_datetime(df.time,utc=True,format='ISO8601')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#888','axes.labelcolor':'#333','xtick.color':'#555','ytick.color':'#555','axes.titlesize':10,'axes.titleweight':'bold','figure.dpi':150,'savefig.dpi':200})
SH,DP='#d95f02','#1f78b4'; INK='#333'
lon_e=np.arange(60,78.01,.5); lat_e=np.arange(23,38.01,.5); nr,nc=30,36
def mapax(ax,title=None):
    ax.set_xlim(60,78); ax.set_ylim(23,38); ax.set_aspect(1/np.cos(np.radians(30)))
    ax.set_xlabel('Longitude (°E)'); ax.set_ylabel('Latitude (°N)'); ax.grid(color='#ddd',lw=.5); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(True)
    if title: ax.set_title(title,loc='left')
ZONES=[('Hindu Kush–Pamir',(69.2,38.4)), ]
def zlabels(ax,items):
    for t,(x,y) in items: ax.text(x,y,t,fontsize=7.5,color=INK,ha='center',bbox=dict(fc='white',ec='none',alpha=.7,pad=1))
# F1 epicentres
fig,ax=plt.subplots(figsize=(7.5,6.2)); mapax(ax,'Earthquake epicentres, M≥4.0, 2000–2025 (n = %d)'%len(df))
for cls,c,l in [('deep',DP,'Deep (>70 km)'),('shallow',SH,'Shallow (≤70 km)')]:
    d=df[df.depth_class==cls]; ax.scatter(d.longitude,d.latitude,s=(d.mag-3.2)**3*1.6,c=c,alpha=.45,lw=.2,ec='white',label=f'{l}, n={len(d)}')
ax.legend(loc='lower right',frameon=True,framealpha=1,fontsize=8); 
fig.text(.5,.005,'Marker size scales with magnitude. The 23–38°N, 60–78°E box includes parts of Afghanistan, Tajikistan, China and India.',fontsize=7,color='#555',ha='center')
fig.tight_layout(rect=(0,.03,1,1)); fig.savefig(f'{FIG}/fig1_epicentres.png'); plt.close()
# F2 catalogue quality
fig,ax=plt.subplots(1,2,figsize=(8.5,3.4))
b=np.round(np.arange(4.0,7.9,.1),1); h,_=np.histogram(df.mag,bins=np.append(b-.05,b[-1]+.05))
ax[0].semilogy(b[h>0],h[h>0],'o',ms=3.5,c=DP); ax[0].axvline(P['mc'],c=SH,ls='--',lw=1.2); ax[0].text(P['mc']+.05,h.max()*.5,f"Mc = {P['mc']:.1f}\n(max. curvature)",color=INK,fontsize=8)
ax[0].set_xlabel('Magnitude'); ax[0].set_ylabel('Events per 0.1 magnitude bin'); ax[0].set_title(f"Frequency–magnitude (b ≈ {R['b_value']:.2f} above Mc)",loc='left'); ax[0].grid(color='#eee')
yc=df.groupby(['year','depth_class']).size().unstack(fill_value=0)
ax[1].bar(yc.index,yc['shallow'],color=SH,label='Shallow',width=.8); ax[1].bar(yc.index,yc['deep'],bottom=yc['shallow'],color=DP,label='Deep',width=.8)
ax[1].set_title('Events per year',loc='left'); ax[1].set_xlabel('Year'); ax[1].legend(frameon=False,fontsize=8); ax[1].grid(axis='y',color='#eee')
fig.tight_layout(); fig.savefig(f'{FIG}/fig2_catalogue_quality.png'); plt.close()
# F3 KDE
from sklearn.neighbors import KernelDensity
from pyproj import Transformer
tr=Transformer.from_crs(4326,32642,always_xy=True)
lon=np.arange(60,78.01,.1); lat=np.arange(23,38.01,.1); LON,LAT=np.meshgrid(lon,lat); gx,gy=tr.transform(LON.ravel(),LAT.ravel())
def kde(d):
    kd=KernelDensity(bandwidth=40,kernel='gaussian').fit(np.c_[d.x_utm42n_km,d.y_utm42n_km]); z=np.exp(kd.score_samples(np.c_[gx,gy]/1000))*len(d)*1000
    return z.reshape(LON.shape)
fig,axs=plt.subplots(1,2,figsize=(10,4.6))
for ax,(nm,cond,cm) in zip(axs,[('Shallow (≤70 km), declustered',(df.depth<=70)&df.mainshock,'Oranges'),('Deep (>70 km), declustered',(df.depth>70)&df.mainshock,'Blues')]):
    d=df[cond]; z=kde(d); mapax(ax,nm+f' (n={len(d)})'); im=ax.pcolormesh(LON,LAT,z,cmap=cm,shading='auto',vmin=0); cb=fig.colorbar(im,ax=ax,shrink=.75,pad=.02); cb.set_label('Events per 1000 km² (Gaussian kernel, 40 km)')
    ax.scatter(d.longitude,d.latitude,s=1.2,c='k',alpha=.25)
fig.tight_layout(); fig.savefig(f'{FIG}/fig3_kernel_density.png'); plt.close()
# F4 Ripley
fig,ax=plt.subplots(figsize=(6.5,4)); rr=np.arange(10,401,10)
cols={'Shallow <=70 km (declustered)':SH,'Deep >70 km (declustered)':DP,'All events (raw)':'#555'}
for k,(L,lo,hi) in D['ripley'].items():
    ax.plot(rr,L,c=cols[k],lw=1.8,label=k.replace('<=','≤').replace('>','>').replace('(declustered)','(declustered)')); ax.fill_between(rr,lo,hi,color=cols[k],alpha=.15,lw=0)
ax.axhline(0,c='#888',lw=.8); ax.set_xlabel('Distance r (km)'); ax.set_ylabel('L(r) − r (km)'); ax.set_title("Ripley's L function (shaded = 99 CSR simulations; above = clustered)",loc='left',fontsize=9); ax.legend(frameon=False,fontsize=8); ax.grid(color='#eee')
fig.tight_layout(); fig.savefig(f'{FIG}/fig4_ripley_L.png'); plt.close()
# F5 Moran scatter
wq=lat2W(30,36,rook=False); wq.transform='r'
cnt=D['cnts']['Shallow <=70 km (declustered)'][0]; z=(cnt-cnt.mean())/cnt.std(); lag=wq.sparse@z; I=P['T_global'].set_index('Scenario').loc['Shallow <=70 km (declustered)','Moran_I_queen']
fig,ax=plt.subplots(figsize=(4.8,4.4)); cl=D['res_main']['Shallow <=70 km (declustered)']['cl']
ax.scatter(z,lag,s=9,c='#999',alpha=.5,lw=0); 
for q,c,l in [(1,'#c0392b','High–High'),(3,'#2c6fbb','Low–Low'),(2,'#7fb3e6','Low–High'),(4,'#f1a9a0','High–Low')]:
    m=cl==q; ax.scatter(z[m],lag[m],s=14,c=c,lw=0,label=f'{l} (p<0.05)')
xs=np.array([z.min(),z.max()]); ax.plot(xs,I*xs,c=INK,lw=1.2); ax.axhline(0,c='#bbb',lw=.7); ax.axvline(0,c='#bbb',lw=.7)
ax.set_xlabel('Standardised event count in cell'); ax.set_ylabel('Spatial lag (queen, row-standardised)'); ax.set_title(f"Moran scatterplot, I = {I:.3f}",loc='left'); ax.legend(frameon=False,fontsize=7,loc='upper left')
fig.tight_layout(); fig.savefig(f'{FIG}/fig5_moran_scatter.png'); plt.close()
# F6 LISA + Gi*
lisa_cols=['#f2f2f2','#c0392b','#7fb3e6','#2c6fbb','#f1a9a0']; lc=ListedColormap(lisa_cols)
div=LinearSegmentedColormap.from_list('d',['#2c6fbb','#f2f2f2','#c0392b'])
fig,axs=plt.subplots(2,2,figsize=(10.5,9.4))
for r,(nm,key) in enumerate([('Shallow (≤70 km), declustered','Shallow <=70 km (declustered)'),('Deep (>70 km), declustered','Deep >70 km (declustered)')]):
    rm=D['res_main'][key]; ax=axs[r,0]; mapax(ax,f'LISA clusters – {nm}')
    ax.pcolormesh(lon_e,lat_e,rm['cl'].reshape(nr,nc),cmap=lc,vmin=0,vmax=4,ec='white',lw=.2)
    ax.legend(handles=[Patch(fc=c,label=l) for c,l in zip(lisa_cols[1:],['High–High','Low–High','Low–Low','High–Low'])]+[Patch(fc=lisa_cols[0],ec='#ccc',label='Not significant')],fontsize=7.5,loc='upper center',bbox_to_anchor=(.5,-.16),ncol=3,frameon=False,title='Significant at p < 0.05',title_fontsize=7.5)
    ax=axs[r,1]; mapax(ax,f'Getis-Ord Gi* z-score – {nm}'); zz=np.where(rm['p']<0.05,rm['Zs'],np.nan)
    ax.pcolormesh(lon_e,lat_e,np.zeros((nr,nc)),cmap=ListedColormap(['#f2f2f2']),ec='white',lw=.2)
    im=ax.pcolormesh(lon_e,lat_e,zz.reshape(nr,nc),cmap=div,vmin=-6,vmax=6,ec='white',lw=.2); fig.colorbar(im,ax=ax,shrink=.7,pad=.02).set_label('Gi* z-score (shown where p<0.05)')
fig.tight_layout(); fig.savefig(f'{FIG}/fig6_lisa_gistar.png'); plt.close()
# F7 semivariograms
fig,axs=plt.subplots(1,3,figsize=(11,3.4)); 
for ax,(k,(h,g,n,bn,out)) in zip(axs,D['vario'].items()):
    ax.scatter(h,g,s=np.clip(n/n.max()*60,8,60),c=DP,alpha=.8,lw=0); v=out[bn]; xs=np.linspace(1,h.max(),200)
    f={'Spherical':lambda h,n0,s,r: np.where(h<r,n0+s*(1.5*h/r-0.5*(h/r)**3),n0+s),'Exponential':lambda h,n0,s,r:n0+s*(1-np.exp(-3*h/r)),'Gaussian':lambda h,n0,s,r:n0+s*(1-np.exp(-3*(h/r)**2))}[bn]
    ax.plot(xs,f(xs,*v['p']),c=SH,lw=1.8); ax.set_title(k,loc='left',fontsize=9); ax.set_xlabel('Lag distance (km)'); ax.set_ylabel('Semivariance'); ax.grid(color='#eee')
    ax.text(.97,.05,f"{bn}\nnugget={v['nugget']:.3g}  sill={v['sill']:.3g}\nrange={v['range_km']:.0f} km",transform=ax.transAxes,ha='right',va='bottom',fontsize=7.5,bbox=dict(fc='white',ec='#ddd'))
fig.tight_layout(); fig.savefig(f'{FIG}/fig7_semivariograms.png'); plt.close()
# F8 kriging
fig,axs=plt.subplots(1,2,figsize=(10.5,4.6),gridspec_kw={'width_ratios':[1.5,1]})
ax=axs[0]; mapax(ax,'Ordinary kriging of mean magnitude (shallow, declustered)')
im=ax.pcolormesh(A['g2lon'],A['g2lat'],A['kp'].reshape(A['g2lon'].shape),cmap='Oranges',shading='auto'); fig.colorbar(im,ax=ax,shrink=.75,pad=.02).set_label('Predicted mean magnitude (mb)')
Pk=D['Pk']; ax=axs[1]; zk=D['zk']; lo=D['loo']
ax.scatter(zk,lo,s=10,c=DP,alpha=.6,lw=0); lim=[min(zk.min(),lo.min())-.05,max(zk.max(),lo.max())+.05]; ax.plot(lim,lim,c='#888',lw=1); ax.set_xlabel('Observed cell-mean magnitude'); ax.set_ylabel('Leave-one-out kriged value')
ax.set_title(f"Cross-validation: RMSE {R['krig_cv_rmse']:.3f} vs SD {R['krig_cv_baseline_sd']:.3f}; r = {R['krig_cv_r']:.2f}",loc='left',fontsize=8.5); ax.grid(color='#eee')
fig.tight_layout(); fig.savefig(f'{FIG}/fig8_kriging.png'); plt.close()
# F9 models
y=A['y']; fig,axs=plt.subplots(1,3,figsize=(11.5,3.8))
for ax,(nm,p,c) in zip(axs[:2],[('OLS',A['oof_ols'],DP),('Random Forest',A['oof_rf'],SH)]):
    ax.scatter(y,p,s=9,c=c,alpha=.5,lw=0); m=max(y.max(),p.max()); ax.plot([0,m],[0,m],c='#888',lw=1); ax.set_xlabel('Observed events per cell, 2013–2025'); ax.set_ylabel('Predicted (spatial block CV)')
    t=P['Tm'].loc[f'{nm} (spatial block CV)']; ax.set_title(f"{nm}: R² = {t.R2:.2f}, RMSE = {t.RMSE:.2f}",loc='left'); ax.grid(color='#eee')
PI=P['PI'].iloc[::-1]; axs[2].barh(PI.Predictor,PI.iloc[:,1],color=SH); axs[2].set_xlabel('Increase in RMSE when shuffled'); axs[2].set_title('RF permutation importance',loc='left'); axs[2].grid(axis='x',color='#eee')
fig.tight_layout(); fig.savefig(f'{FIG}/fig9_models.png'); plt.close()
print('ok')
