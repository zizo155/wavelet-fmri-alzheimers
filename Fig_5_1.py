# -*- coding: utf-8 -*-
"""Figure 5.1 - the analytic Morlet filter bank, drawn from the MATLAB output.

Data: psi_hat and f_axis exported from cwtfilterbank in wavelet_summaries.mat.
Linear frequency axis, so that the constant-Q character of the bank is visible:
the filters broaden with centre frequency instead of all looking alike.
No bands are named or marked - this figure shows the bank itself.
"""
from pathlib import Path
import h5py, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

U='data/wavelet_summaries.mat'  # produced by matlab/04_figures/Step5_Wavelet_Summaries.m
with h5py.File(U,'r') as h:
    P=np.array(h['psi_hat']).T          # 31 filters x 193 frequency points
    f=np.array(h['f_axis']).ravel()
    fc=np.array(h['fb_freqs']).ravel()  # centre frequencies, high -> low

plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
fig,ax=plt.subplots(figsize=(6.3,2.9))

order=np.argsort(fc)                    # draw slowest first
cmap=plt.get_cmap('viridis')
for rank,k in enumerate(order):
    ax.plot(f,P[k],lw=0.9,color=cmap(0.12+0.78*rank/(len(order)-1)))

ax.set_xlim(0,0.092); ax.set_ylim(0,2.15)
ax.set_xlabel('frequency (Hz)')
ax.set_ylabel('filter response')
ax.spines[['top','right']].set_visible(False)
ax.set_xticks([0,0.02,0.04,0.06,0.08])

sm=plt.cm.ScalarMappable(cmap=cmap,norm=plt.Normalize(fc.min(),fc.max()))
cb=fig.colorbar(sm,ax=ax,pad=0.02,fraction=0.045)
cb.set_label('centre frequency (Hz)',fontsize=7.5)
cb.ax.tick_params(labelsize=7); cb.outline.set_visible(False)

OUT=Path('.')
fig.savefig(OUT/'fig_wav_filterbank.pdf',bbox_inches='tight',pad_inches=0.12)
fig.savefig(OUT/'fig_wav_filterbank.png',dpi=220,bbox_inches='tight',pad_inches=0.12)
plt.close(fig); print('saved')
