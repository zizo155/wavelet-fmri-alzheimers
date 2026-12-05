exec(open('data.py').read())
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#52514e','axes.labelcolor':'#0b0b0b','xtick.color':'#52514e','ytick.color':'#52514e','axes.linewidth':0.6})
INK='#0b0b0b'; INK2='#52514e'; GRID='#e4e3df'
MODELS=['LogReg','SVM','RandomForest','XGBoost','MLP']
SHORT={'LogReg':'LR','SVM':'SVM','RandomForest':'RF','XGBoost':'XGB','MLP':'MLP'}
COL={'LogReg':'#2a78d6','SVM':'#eb6834','RandomForest':'#1baf7a','XGBoost':'#eda100','MLP':'#e87ba4'}
MARK={'LogReg':'o','SVM':'s','RandomForest':'^','XGBoost':'D','MLP':'v'}
FSO=['Parcel level','Network level','Global graph','Nodal graph','Single nodal measure']
FSCOL={'Parcel level':'#2a78d6','Network level':'#eb6834','Global graph':'#1baf7a','Nodal graph':'#eda100','Single nodal measure':'#4a3aa7'}
BL={'B1':'0.01–0.02 Hz','B2':'0.02–0.04 Hz','B3':'0.04–0.08 Hz'}
DIV=LinearSegmentedColormap.from_list('d',[(0,'#b5461f'),(0.25,'#eb6834'),(0.5,'#f3f2ee'),(0.75,'#2a78d6'),(1,'#154a8a')])
def save(f,n): f.savefig(f'figs/{n}.pdf',bbox_inches='tight',pad_inches=0.02); f.savefig(f'figs/{n}.png',dpi=200,bbox_inches='tight',pad_inches=0.02); plt.close(f)
BA='test_balanced_accuracy'

# ---------- 1. model x configuration heatmap ----------
f,a1=plt.subplots(1,1,figsize=(6.3,2.6))
four=df[df.fskey!='bymetric']; cols=[(fs,c,b) for fs in FSO[:4] for c in ['magnitude','phase'] for b in ['B1','B2','B3']]
M=np.array([[four[(four.fs==fs)&(four.comp==c)&(four.band==b)&(four.model==m)][BA].iloc[0] for (fs,c,b) in cols] for m in MODELS])
im=a1.imshow(M,cmap=DIV,vmin=0.3,vmax=0.7,aspect='auto')
for j in range(M.shape[1]):
    i=M[:,j].argmax()
    for r in range(5):
        v=M[r,j]; a1.text(j,r,f'{v:.2f}'[1:],ha='center',va='center',fontsize=5.6,color=('white' if v>0.64 or v<0.36 else INK),fontweight=('bold' if v==M[:,j].max() else 'normal'))
    for r in np.where(M[:,j]==M[:,j].max())[0]: a1.add_patch(Rectangle((j-.5,r-.5),1,1,fill=False,ec=INK,lw=0.9))
a1.set_yticks(range(5)); a1.set_yticklabels([MODELNAME[m] for m in MODELS])
a1.set_xticks(range(24)); a1.set_xticklabels([b for (_,_,b) in cols],fontsize=6)
for k in range(1,4): a1.axvline(6*k-.5,color='white',lw=3)
for k in range(4): a1.axvline(6*k+2.5,color='white',lw=1)
for k,fs in enumerate(FSO[:4]):
    a1.text(6*k+2.5,-1.45,fs,ha='center',fontsize=7.5,fontweight='bold',color=INK)
    a1.text(6*k+1,-0.85,'magnitude',ha='center',fontsize=6.3,color=INK2); a1.text(6*k+4,-0.85,'phase',ha='center',fontsize=6.3,color=INK2)
a1.tick_params(length=0); [s.set_visible(False) for s in a1.spines.values()]
a1.set_title('Every model, component and band, for the four feature sets',loc='left',fontsize=8,pad=34,color=INK)
cb=f.colorbar(im,ax=a1,orientation='vertical',fraction=0.025,pad=0.02,ticks=[0.3,0.4,0.5,0.6,0.7]); cb.set_label('test balanced accuracy (chance = 0.5)',fontsize=7); cb.outline.set_visible(False)
save(f,'fig_cls_heatmap')


# ---------- 3. model competition ----------
f,a=plt.subplots(1,1,figsize=(4.6,2.5))
order=df.groupby('model')[BA].mean().sort_values().index.tolist()
rng=np.random.default_rng(1)
for i,m in enumerate(order):
    v=df[df.model==m][BA].values
    a.scatter(v,i+rng.uniform(-0.22,0.22,len(v)),s=6,color=COL[m],alpha=0.45,lw=0,zorder=2)
    q1,q2,q3=np.percentile(v,[25,50,75]); a.plot([q1,q3],[i,i],color=INK,lw=2.2,zorder=3,solid_capstyle='butt'); a.plot(q2,i,'|',color='white',ms=6,mew=1.5,zorder=4)
    a.plot(v.mean(),i,'D',color=INK,ms=4,zorder=5); a.text(0.78,i,f'{v.mean():.3f}',va='center',fontsize=6.5,color=INK)
a.set_yticks(range(5)); a.set_yticklabels([MODELNAME[m] for m in order]); a.axvline(0.5,ls='--',lw=0.8,color=INK2)
a.set_xlim(0.33,0.8); a.set_xlabel('test balanced accuracy (300 configurations)'); a.text(0.78,4.55,'mean',fontsize=6.5,color=INK2)
a.set_title('Test balanced accuracy of every configuration, by model',loc='left',fontsize=8)
save(f,'fig_cls_models')

# ---------- 4. confusion matrices ----------
bestrows=df.loc[df.groupby('fs')[BA].idxmax()].set_index('fs').loc[FSO]
f,axs=plt.subplots(1,5,figsize=(6.3,1.95))
seq=LinearSegmentedColormap.from_list('s',['#f3f2ee','#2a78d6'])
for ax,(fs,r) in zip(axs,bestrows.iterrows()):
    C=np.array([[r.TN,r.FP],[r.FN,r.TP]]); P=C/C.sum(1,keepdims=True)
    ax.imshow(P,cmap=seq,vmin=0,vmax=1)
    for i in range(2):
        for j in range(2): ax.text(j,i,f'{C[i,j]}\n{100*P[i,j]:.0f}%',ha='center',va='center',fontsize=6.8,color=('white' if P[i,j]>0.6 else INK))
    ax.set_xticks([0,1]); ax.set_xticklabels(['CN','PT'],fontsize=6.5); ax.set_yticks([0,1]); ax.set_yticklabels(['CN','PT'],fontsize=6.5)
    ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
    lab=fs.replace('Single nodal measure','Single measure')
    ax.set_title(f"{lab}\n{r.comp[:5] if r.comp=='phase' else 'magn.'}, {r.band}, {SHORT[r.model]}\nBA = {r[BA]:.3f}",fontsize=6.3)
axs[0].set_ylabel('true class',fontsize=7); f.text(0.5,0.17,'predicted class',ha='center',fontsize=7)
f.subplots_adjust(wspace=0.35)
save(f,'fig_cls_confusion')

# ---------- 5. ROC space ----------
f,ax=plt.subplots(figsize=(3.9,3.7))
for m in MODELS:
    s=df[df.model==m]; ax.scatter(1-s.test_specificity+rng.uniform(-.006,.006,len(s)),s.test_recall+rng.uniform(-.006,.006,len(s)),s=12,marker=MARK[m],color=COL[m],alpha=0.55,lw=0,label=MODELNAME[m])
ax.plot([0,1],[0,1],ls='--',lw=0.8,color=INK2); ax.text(0.97,0.92,'chance',rotation=45,ha='right',fontsize=6,color=INK2)
for k,(fs,r) in enumerate(bestrows.iterrows()):
    x,y=1-r.test_specificity,r.test_recall
    ax.scatter(x,y,s=70,facecolor='none',ec=INK,lw=1.1,zorder=5)
    off={'Parcel level':(0.08,0.05),'Network level':(-0.12,0.15),'Global graph':(0.12,-0.02),'Nodal graph':(0.10,-0.12),'Single nodal measure':(-0.20,0.10)}[fs]
    ax.annotate(fs.replace('Single nodal measure','single measure'),(x,y),(x+off[0],y+off[1]),fontsize=6.3,arrowprops=dict(arrowstyle='-',lw=0.5,color=INK),color=INK,zorder=6)
ax.set_xlim(-0.02,1.02); ax.set_ylim(-0.02,1.02); ax.set_aspect('equal')
ax.set_xlabel('1 − specificity (controls misclassified)'); ax.set_ylabel('recall (patients correctly identified)')
ax.grid(color=GRID,lw=0.5); ax.legend(fontsize=6.2,frameon=False,loc='lower right',markerscale=1.1,handletextpad=0.2)
save(f,'fig_cls_rocspace')

# ---------- 6. CV vs test ----------
f,axs=plt.subplots(1,5,figsize=(6.3,1.75),sharex=True,sharey=True)
for ax,m in zip(axs,MODELS):
    s=df[df.model==m]; ax.plot([0.35,0.8],[0.35,0.8],ls='--',lw=0.7,color=INK2)
    ax.scatter(s.cv_balanced_accuracy_mean,s[BA],s=6,color=COL[m],alpha=0.6,lw=0)
    g=(s.cv_balanced_accuracy_mean-s[BA]).mean(); rr=np.corrcoef(s.cv_balanced_accuracy_mean,s[BA])[0,1]
    ax.set_title({'LogReg':'Logistic regr.','SVM':'SVM','RandomForest':'Random forest','XGBoost':'XGBoost','MLP':'MLP'}[m],fontsize=7)
    ax.text(0.36,0.78,f'gap {g:+.3f}\nr = {rr:.2f}',fontsize=6,va='top',color=INK)
    ax.set_xlim(0.35,0.8); ax.set_ylim(0.35,0.8); ax.set_aspect('equal'); ax.set_xticks([0.4,0.6,0.8]); ax.set_yticks([0.4,0.6,0.8]); ax.tick_params(labelsize=6)
axs[0].set_ylabel('test BA',fontsize=7); f.text(0.5,0.02,'cross-validated balanced accuracy (training set)',ha='center',fontsize=7)
save(f,'fig_cls_cv_vs_test')
print('ok')

# ---------- 7/8. CV and test bar charts: feature sets and single measures ----------
FS4=['Parcel level','Network level','Global graph','Nodal graph']
NF={'Parcel level':'4,950','Network level':'28','Global graph':'6','Nodal graph':'600'}
MEAS=['degree','strength','clustering','betweenness','eigenvector','participation']
MCOL=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#4a3aa7']
def barfig(kind,what,name):
    # kind: 'fs' or 'measure'; what: 'cv' or 'test'
    cats = FS4 if kind=='fs' else MEAS
    cols = [FSCOL[c] for c in cats] if kind=='fs' else MCOL
    val  = 'cv_balanced_accuracy_mean' if what=='cv' else BA
    f,axs=plt.subplots(1,2,figsize=(6.3,2.7),sharey=True)
    w=0.8/len(cats)
    for ax,comp in zip(axs,['magnitude','phase']):
        for k,c in enumerate(cats):
            sub=df[(df.fs==c)] if kind=='fs' else df[(df.fskey=='bymetric')&(df.measure==c)]
            vals,errs,best=[],[],[]
            for b in ['B1','B2','B3']:
                s=sub[(sub.comp==comp)&(sub.band==b)]
                i=s[val].idxmax(); vals.append(s.loc[i,val]); best.append(SHORT[s.loc[i,'model']])
                errs.append(s.loc[i,'cv_balanced_accuracy_std'] if what=='cv' else 0)
            x=np.arange(3)+(k-(len(cats)-1)/2)*w
            ax.bar(x,[v-0.3 for v in vals],bottom=0.3,width=w*0.86,color=cols[k],zorder=3,
                   label=f'{c} ({NF[c]})' if kind=='fs' else c)
            if what=='cv': ax.errorbar(x,vals,yerr=errs,fmt='none',ecolor=INK,elinewidth=0.7,capsize=1.5,zorder=4)
            for xi,v,m in zip(x,vals,best):
                ax.text(xi,(v+(errs[list(x).index(xi)] if what=='cv' else 0))+0.008,m,ha='center',va='bottom',fontsize=4.8,rotation=90,color=INK2)
        ax.axhline(0.5,ls='--',lw=0.8,color=INK2,zorder=2)
        ax.set_xticks(range(3)); ax.set_xticklabels(['B1','B2','B3'],fontsize=7)
        ax.set_title(comp,fontsize=8.5,color=INK); ax.yaxis.grid(True,color=GRID,lw=0.5,zorder=0)
        ax.set_ylim(0.3,0.85)
    axs[0].set_ylabel(('cross-validated' if what=='cv' else 'test')+' balanced accuracy')
    h,l=axs[0].get_legend_handles_labels()
    f.legend(h,l,loc='lower center',ncol=(4 if kind=='fs' else 6),frameon=False,fontsize=6.3,bbox_to_anchor=(0.5,0.02),handlelength=1,columnspacing=1.0)
    f.subplots_adjust(bottom=0.32,wspace=0.06)
    save(f,name)
barfig('fs','cv','fig_cls_cv_featuresets'); barfig('fs','test','fig_cls_test_featuresets')
barfig('measure','cv','fig_cls_cv_measures'); barfig('measure','test','fig_cls_test_measures')
print('bars ok')
