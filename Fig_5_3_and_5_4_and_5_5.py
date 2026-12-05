exec(open('load.py').read())
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'font.size':7,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
JET=plt.get_cmap('jet')
# network colours: MATLAB lines(5) + white + pink, as in label.m
NETCOL=np.array([[0,0.447,0.741],[0.850,0.325,0.098],[0.929,0.694,0.125],
                 [0.494,0.184,0.556],[0.466,0.674,0.188],[1,1,1],[1,0.654,1]])
NETNAMES=['Visual','SomatoMotor','DorsAttn','SalVentAttn','Limbic','Control','Default']
BANDS=[2,1,0]  # stored order is high, medium, low; displayed low -> high
BLAB=['B1','B2','B3']   # bands are defined in Table 4.2; the figures name them only
G,W,G2=0.025,0.06,0.03   # gap matrix-bar, bar width, gap bar-text (fractions of N)

def bar(ax,x0,y0,w,h,cols,vertical,N):
    n=len(cols)
    for i,c in enumerate(cols):
        if vertical: ax.add_patch(Rectangle((x0,y0+i*h/n),w,h/n,fc=c,ec='none'))
        else:        ax.add_patch(Rectangle((x0+i*w/n,y0),w/n,h,fc=c,ec='none'))
    # separators where the network changes, plus outline (white network stays visible)
    for i in range(1,n):
        if not np.allclose(cols[i],cols[i-1]):
            if vertical: ax.plot([x0,x0+w],[y0+i*h/n]*2,'k-',lw=0.3)
            else:        ax.plot([x0+i*w/n]*2,[y0,y0+h],'k-',lw=0.3)
    ax.add_patch(Rectangle((x0,y0),w,h,fc='none',ec='k',lw=0.4))

def panel(ax,M,netvec,vmin,vmax,names_y=False,names_x=False,cbar=False,cticks=None,grid=False):
    N=M.shape[0]; g,w,g2=G*N,W*N,G2*N
    ax.imshow(M,cmap=JET,vmin=vmin,vmax=vmax,extent=(0,N,N,0),interpolation='nearest')
    cols=NETCOL[np.asarray(netvec)-1]
    if grid:
        for k in range(N+1):
            ax.plot([0,N],[k,k],'k-',lw=0.3); ax.plot([k,k],[0,N],'k-',lw=0.3)
    else:
        b=np.where(np.diff(netvec)!=0)[0]+1
        for k in b:
            ax.plot([0,N],[k,k],'k-',lw=0.15); ax.plot([k,k],[0,N],'k-',lw=0.15)
        ax.add_patch(Rectangle((0,0),N,N,fc='none',ec='k',lw=0.4))
    # network bars: exactly the length of the matrix, separated from it by a small gap
    bar(ax,-g-w,0,w,N,cols,True,N)
    bar(ax,0,N+g,N,w,cols,False,N)
    if names_y:
        for i,nm in enumerate(NETNAMES): ax.text(-g-w-g2,i+0.5,nm,ha='right',va='center',fontsize=6)
    if names_x:
        for i,nm in enumerate(NETNAMES): ax.text(i+0.5,N+g+w+g2,nm,ha='right',va='top',rotation=45,rotation_mode='anchor',fontsize=6)
    if cbar:
        grad=np.linspace(vmax,vmin,256)[:,None]
        ax.imshow(grad,cmap=JET,vmin=vmin,vmax=vmax,extent=(N+g,N+g+w,N,0),aspect='auto')
        ax.add_patch(Rectangle((N+g,0),w,N,fc='none',ec='k',lw=0.4))
        for t in cticks:
            y=N*(vmax-t)/(vmax-vmin)
            ax.plot([N+g+w,N+g+w+0.3*g2],[y,y],'k-',lw=0.4)
            ax.text(N+g+w+g2,y,f'{t:g}',ha='left',va='center',fontsize=6)
    ax.set_xlim(-g-w-0.005*N, N+g+w+0.2*N); ax.set_ylim(N+g+w+0.005*N,-0.005*N)
    ax.set_aspect('equal'); ax.axis('off')

def save(fig,name):
    fig.savefig(name+'.pdf',bbox_inches='tight',pad_inches=0.02)
    fig.savefig(name+'.png',dpi=300,bbox_inches='tight',pad_inches=0.02)
    plt.close(fig)

groups=[('CN',isCN),('PT',isAD)]; comps=[('magnitude',mag),('phase',pha)]
rows=[(g,gm,c,d) for c,d in comps for g,gm in groups]  # CN mag, AD mag, CN phase, AD phase

# ---------- NG1: binarised, 100x100 ----------
fig,axs=plt.subplots(4,6,figsize=(7.2,4.65),gridspec_kw=dict(wspace=0.02,hspace=0.09))
for r,(g,gm,c,d) in enumerate(rows):
    for s,sgn in enumerate(['pos','neg']):
        for j,b in enumerate(BANDS):
            X=d[gm,b]; P=100*((X>0) if sgn=='pos' else (X<0)).mean(0)
            ax=axs[r,3*s+j]
            panel(ax,P,net,0,100,cbar=(3*s+j==5),cticks=[0,25,50,75,100])
            if r==0: ax.set_title(BLAB[j],fontsize=6.5,pad=3)
        axs[r,0].text(-0.2*100,50,f'{g}\n{c}',ha='right',va='center',fontsize=7,fontweight='bold')
fig.text(0.31,0.915,'POSITIVE',ha='center',fontsize=8,fontweight='bold')
fig.text(0.72,0.915,'NEGATIVE',ha='center',fontsize=8,fontweight='bold')
save(fig,'NG1_binarised_100x100')

# ---------- NG2a: group average, 100x100 ----------
VR=(-0.2,0.6); VT=[-0.2,0,0.2,0.4,0.6]
fig,axs=plt.subplots(4,3,figsize=(4.6,5.0),gridspec_kw=dict(wspace=0.02,hspace=0.09))
avg7={}
for r,(g,gm,c,d) in enumerate(rows):
    for j,b in enumerate(BANDS):
        A=d[gm,b].mean(0)
        panel(axs[r,j],A,net,*VR,cbar=(j==2),cticks=VT)
        if r==0: axs[r,j].set_title(BLAB[j],fontsize=6.5,pad=3)
        # 7x7 reduction (self-connections excluded from within-network blocks)
        R=np.zeros((7,7)); Ad=A.copy(); np.fill_diagonal(Ad,np.nan)
        for a in range(7):
            for bb in range(7):
                R[a,bb]=np.nanmean(Ad[np.ix_(net==a+1,net==bb+1)])
        avg7[(r,j)]=R
    axs[r,0].text(-0.2*100,50,f'{g}\n{c}',ha='right',va='center',fontsize=7,fontweight='bold')
save(fig,'NG2a_groupaverage_100x100')

# ---------- NG2b: group average, 7x7 (network names only here) ----------
fig,axs=plt.subplots(4,3,figsize=(6.0,6.7),gridspec_kw=dict(wspace=0.04,hspace=0.09))
for r,(g,gm,c,d) in enumerate(rows):
    for j in range(3):
        panel(axs[r,j],avg7[(r,j)],np.arange(1,8),*VR,names_y=(j==0),names_x=(r==3),
              cbar=(j==2),cticks=VT,grid=True)
        if r==0: axs[r,j].set_title(BLAB[j],fontsize=7,pad=4)
    axs[r,0].text(-5.2,3.5,f'{g} {c}',ha='center',va='center',rotation=90,fontsize=7.5,fontweight='bold')
save(fig,'NG2b_groupaverage_7x7')
print('done')
