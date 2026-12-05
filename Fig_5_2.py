import h5py, numpy as np, pandas as pd
F=h5py.File('data/wavelet_summaries.mat','r')
g=lambda k: np.array(F[k]).T
freqs=g('freqs').ravel(); fbf=g('fb_freqs').ravel(); coi=g('coi').ravel(); inside=g('inside_coi').ravel()
psi=g('psi_hat'); fax=g('f_axis').ravel()
mag=g('mag_mean')   # N x R x S
mstd=g('mag_std'); wrap=g('wrap_rate') # N x R x 3
ex_m=g('example_mag'); ex_p=g('example_phase') # 2 x S x T
isCN=g('isCN').ravel().astype(bool); isAD=g('isAD').ravel().astype(bool)
repr_=g('repr').ravel().astype(int); par=int(g('example_parcel').item())
bands=[np.array(F[F['band_idx'][i,0]]).ravel().astype(int) for i in range(3)]
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#52514e','xtick.color':'#52514e','ytick.color':'#52514e','axes.linewidth':0.6})
INK='#0b0b0b'; INK2='#52514e'; GRID='#e4e3df'; CCN='#2a78d6'; CAD='#eb6834'
BCOL=['#4a3aa7','#eda100','#1baf7a']  # high, medium, low (band index order)
BNAME=['0.0400–0.0800 Hz','0.0200–0.0373 Hz','0.0100–0.0187 Hz']
edges=[np.sqrt(0.0187*0.02) ,np.sqrt(0.0373*0.04)]
edges=[np.sqrt(freqs[20]*freqs[21]), np.sqrt(freqs[10]*freqs[11])]
def save(f,n): f.savefig(f'{n}.pdf',bbox_inches='tight',pad_inches=0.02); f.savefig(f'{n}.png',dpi=200,bbox_inches='tight',pad_inches=0.02); plt.close(f)
def logx(ax):
    ax.set_xscale('log'); ax.xaxis.set_major_locator(FixedLocator([0.01,0.02,0.04,0.08])); ax.xaxis.set_minor_locator(NullLocator()); ax.set_xticklabels(['0.01','0.02','0.04','0.08'])
band_of=np.zeros(31,int)
for b,idx in enumerate(bands): band_of[idx-1]=b
# ---------- A. filter bank ----------
T=192; dt=3.0; P=1/freqs; tau=np.sqrt(2)*P/1.033; free=np.clip((T*dt-2*tau)/(T*dt),0,1)
f,(a,b)=plt.subplots(1,2,figsize=(6.3,2.4),gridspec_kw=dict(wspace=0.32))
H=np.abs(psi)
for s in range(31): a.plot(fax[1:],H[s,1:],color=BCOL[band_of[s]],lw=0.8)
for e in edges: a.axvline(e,ls='--',lw=0.7,color=INK2)
logx(a); a.set_xlim(0.006,0.13); a.set_xlabel('frequency (Hz)'); a.set_ylabel('|filter response|')
for bb in range(3): a.plot([],[],color=BCOL[bb],label=BNAME[bb])
a.legend(frameon=False,fontsize=6.3,loc='upper center',bbox_to_anchor=(0.5,1.0),ncol=3,handlelength=1.0,columnspacing=0.6)
a.set_title('(a) Frequency responses of the 31 filters',loc='left',fontsize=8); a.set_ylim(0,2.5)
for bb in range(3):
    idx=bands[bb]-1; b.plot(freqs[idx],100*free[idx],'o-',color=BCOL[bb],ms=3,lw=1)
for e in edges: b.axvline(e,ls='--',lw=0.7,color=INK2)
logx(b); b.set_xlim(0.009,0.088); b.set_ylim(0,100); b.set_xlabel('centre frequency (Hz)'); b.set_ylabel('scan free of edge effects (%)'); b.yaxis.grid(True,color=GRID,lw=0.5)
ax2=b.twinx(); ax2.plot(freqs,576*freqs,color=INK2,lw=0.8,ls=':'); ax2.set_ylabel('cycles per scan',color=INK2); ax2.set_ylim(0,50); ax2.spines['right'].set_visible(True)
b.set_title('(b) Temporal coverage per scale',loc='left',fontsize=8)
save(f,'fig_wav_filterbank')
# ---------- B. example scalograms ----------
tt=np.arange(T)*dt
f,axs=plt.subplots(2,2,figsize=(6.3,4.0),sharex=True,sharey=True,gridspec_kw=dict(hspace=0.22,wspace=0.08))
labs=['Cognitively normal participant','Participant with dementia']
vmax=np.percentile(ex_m,99)
for g in range(2):
    im1=axs[g,0].pcolormesh(tt,freqs,ex_m[g],cmap='viridis',vmin=0,vmax=vmax,shading='nearest',rasterized=True)
    im2=axs[g,1].pcolormesh(tt,freqs,ex_p[g],cmap='twilight',vmin=-np.pi,vmax=np.pi,shading='nearest',rasterized=True)
    for ax in axs[g]:
        ax.set_yscale('log'); ax.yaxis.set_major_locator(FixedLocator([0.01,0.02,0.04,0.08])); ax.yaxis.set_minor_locator(NullLocator()); ax.set_yticklabels(['0.01','0.02','0.04','0.08'])
        for e in edges: ax.axhline(e,ls='--',lw=0.8,color='white')
        tauc=np.sqrt(2)*(1/freqs)/1.033; ax.plot(tauc,freqs,color='white',lw=0.8); ax.plot(576-tauc,freqs,color='white',lw=0.8)
        ax.set_xlim(0,573)
    axs[g,0].set_ylabel(f'{labs[g]}\nfrequency (Hz)',fontsize=7)
axs[0,0].set_title('(a) magnitude',loc='left',fontsize=8); axs[0,1].set_title('(b) phase',loc='left',fontsize=8)
axs[1,0].set_xlabel('time (s)'); axs[1,1].set_xlabel('time (s)')
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
for col,im,lab,ticks in [(0,im1,'magnitude (a.u.)',None),(1,im2,'phase (rad)',[-np.pi,0,np.pi])]:
    cax=inset_axes(axs[1,col],width='60%',height='5%',loc='lower center',bbox_to_anchor=(0,-0.42,1,1),bbox_transform=axs[1,col].transAxes,borderpad=0)
    cb=f.colorbar(im,cax=cax,orientation='horizontal',ticks=ticks); cb.set_label(lab,fontsize=7); cb.outline.set_visible(False)
    if ticks: cb.ax.set_xticklabels(['−π','0','π'])
axs[1,0].set_xlabel('time (s)',labelpad=1); axs[1,1].set_xlabel('time (s)',labelpad=1)
save(f,'fig_wav_examples')
# ---------- C. spectra ----------
spec=mag.mean(1)
def ci(x): m=x.mean(0); se=x.std(0,ddof=1)/np.sqrt(len(x)); return m,m-1.96*se,m+1.96*se
def dd(a,b_): return (a.mean(0)-b_.mean(0))/np.sqrt(((len(a)-1)*a.var(0,ddof=1)+(len(b_)-1)*b_.var(0,ddof=1))/(len(a)+len(b_)-2))
f,(a,b,c)=plt.subplots(1,3,figsize=(6.3,2.3),gridspec_kw=dict(width_ratios=[1.25,1.25,1],wspace=0.42))
for x,col,lab in [(spec[isCN],CCN,f'CN (n = {isCN.sum()})'),(spec[isAD],CAD,f'diseased (n = {isAD.sum()})')]:
    m,lo,hi=ci(x); a.fill_between(freqs,lo,hi,color=col,alpha=0.2,lw=0); a.plot(freqs,m,color=col,lw=1.5,label=lab)
for e in edges: a.axvline(e,ls='--',lw=0.7,color=INK2)
logx(a); a.set_xlabel('frequency (Hz)'); a.set_ylabel('mean magnitude (a.u.)'); a.legend(frameon=False,fontsize=6.3,loc='lower center'); a.yaxis.grid(True,color=GRID,lw=0.5)
a.set_title('(a) Amplitude spectrum',loc='left',fontsize=8)
d=dd(spec[isAD],spec[isCN]); p=stats.ttest_ind(spec[isAD],spec[isCN],equal_var=False).pvalue
b.axhline(0,color=INK2,lw=0.6); b.plot(freqs,d,'-',color=INK,lw=1)
b.scatter(freqs,d,s=12,color=[CAD if pv<0.05 else '#9d9c97' for pv in p],zorder=3)
for e in edges: b.axvline(e,ls='--',lw=0.7,color=INK2)
logx(b); b.set_ylim(-0.3,0.5); b.set_xlabel('frequency (Hz)'); b.set_ylabel("Cohen's d (diseased − CN)"); b.yaxis.grid(True,color=GRID,lw=0.5)
b.set_title("(b) Group effect per scale",loc='left',fontsize=8)
rel=spec/spec.sum(1,keepdims=True); order=[2,1,0]
for k,bb in enumerate(order):
    idx=bands[bb]-1
    for j,(msk,col) in enumerate([(isCN,CCN),(isAD,CAD)]):
        x=100*rel[msk][:,idx].sum(1); m=x.mean(); se=x.std(ddof=1)/np.sqrt(len(x))
        c.bar(k+(j-0.5)*0.36,m,width=0.34,color=col); c.errorbar(k+(j-0.5)*0.36,m,yerr=1.96*se,color=INK,lw=0.8,capsize=2)
c.set_xticks(range(3)); c.set_xticklabels(['0.0100–\n0.0187','0.0200–\n0.0373','0.0400–\n0.0800'],fontsize=6.3); c.set_ylabel('share of total magnitude (%)'); c.set_ylim(0,60); c.yaxis.grid(True,color=GRID,lw=0.5)
c.set_title('(c) Relative distribution',loc='left',fontsize=8); c.set_xlabel('band (Hz)')
save(f,'fig_wav_spectra')
print('ok')
