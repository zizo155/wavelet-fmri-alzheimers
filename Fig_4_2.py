# -*- coding: utf-8 -*-
"""Figure 4.2 - connectivity matrices and the construction of the feature vector.

(a) magnitude connectivity matrix of one participant in B3
(b) phase connectivity matrix of the same participant and band
(c) only the upper triangle is read out into the feature vector

Rebuilt from the study data. The earlier version carried an annotation about
the 7x7 matrix giving 28 features and about the diagonal being kept at the
network level; that annotation has been removed.
"""
from pathlib import Path
import numpy as np, h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

U = 'data/'  # folder holding the connectivity .mat files (not included)
OUT = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans',
                     'pdf.fonttype': 42})
INK, EDGE, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def load(fn, var):
    with h5py.File(U + fn, 'r') as h:
        m = np.array(h[var])
    return m.transpose(np.arange(m.ndim)[::-1])


mag = load('pearson_magnitude_100_3.mat', 'pearson_magnitude')
pha = load('pearson_phase_100_3.mat', 'pearson_phase')

SUBJ = 0
BAND = 0            # stored order is fastest first, so index 0 is B3
M, P = mag[SUBJ, BAND], pha[SUBJ, BAND]

fig = plt.figure(figsize=(6.3, 2.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.34)

for k, (Z, title) in enumerate([(M, '(a)  magnitude connectivity\n' + r'$100 \times 100$, B3'),
                                (P, '(b)  phase connectivity\n' + r'$100 \times 100$, B3')]):
    ax = fig.add_subplot(gs[k])
    im = ax.imshow(Z, cmap='jet', vmin=-0.3, vmax=0.8, interpolation='nearest')
    ax.set_title(title, loc='left', fontsize=7.4, color=INK, pad=4, linespacing=1.3)
    ax.set_xticks([0, 49, 99]); ax.set_yticks([0, 49, 99])
    ax.set_xticklabels(['1', '50', '100'], fontsize=6.5)
    ax.set_yticklabels(['1', '50', '100'], fontsize=6.5)
    ax.set_xlabel('parcel', fontsize=7, labelpad=1)
    if k == 0:
        ax.set_ylabel('parcel', fontsize=7, labelpad=1)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6); cb.outline.set_visible(False)

# ---- (c) which entries become features -------------------------------
ax = fig.add_subplot(gs[2])
n = 12
upper = np.full((n, n), np.nan)
iu = np.triu_indices(n, k=1)
upper[iu] = 1.0
ax.imshow(np.zeros((n, n)), cmap='Greys', vmin=0, vmax=1)
ax.imshow(upper, cmap='Blues', vmin=0, vmax=1.6, interpolation='nearest')
for i in range(n + 1):
    ax.axhline(i - 0.5, color=GRID, lw=0.4)
    ax.axvline(i - 0.5, color=GRID, lw=0.4)
ax.add_patch(Rectangle((-0.5, -0.5), n, n, fill=False, ec=EDGE, lw=0.8))
ax.plot([-0.5, n - 0.5], [-0.5, n - 0.5], color=INK, lw=0.9)
ax.set_title('(c) Read-out', loc='left', fontsize=8, color=INK, pad=4)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel('upper triangle only', fontsize=7, labelpad=3, color=INK)
ax.text(n * 0.22, n * 0.80, 'discarded', ha='center', va='center',
        fontsize=6.8, color=EDGE, style='italic')
ax.text(n * 0.70, n * 0.26, 'kept', ha='center', va='center',
        fontsize=6.8, color='#1d4f91')

for ext, dpi in (('pdf', 300), ('png', 220)):
    fig.savefig(OUT / f'fig_matrices_vectorisation.{ext}', dpi=dpi,
                bbox_inches='tight', pad_inches=0.02)
plt.close(fig)
print('saved fig_matrices_vectorisation')
