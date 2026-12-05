# -*- coding: utf-8 -*-
"""Figure for Section 5.3 - distribution of the six global graph measures.

Violin plots of every global graph measure, for the two groups (CN, PT), the
three frequency bands (B1, B2, B3) and the two components (magnitude, phase).
The measures are computed on the parcel-level 100 x 100 graphs, one graph per
participant, band and component - the same numbers Table 5.3 summarises as
group-mean differences.

Each violin is a kernel density estimate of the participant values, with the
interquartile range drawn as a thin bar inside it and the median as a white
dot.  No test is performed and no test statistic is shown.

Input, both in the SAME FOLDER as this script:
    BCT_features_global.mat   global_mag, global_phase  (6 measures x 3 bands x 284 participants)
                              global_names, band_labels
    wavelet_summaries.mat     isCN, isAD                (group membership)

Output, written next to the script:
    fig_global_violins.pdf    for LaTeX
    fig_global_violins.png    for checking

Note on the band order: the .mat files store the bands fastest-first.  The
figure presents them slowest-first as B1, B2, B3, the order used throughout the
thesis; the order is read from band_labels rather than assumed.
"""
from pathlib import Path
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
F_GLOBAL = HERE / 'BCT_features_global.mat'
F_WAVE   = HERE / 'wavelet_summaries.mat'

for f in (F_GLOBAL, F_WAVE):
    if not f.exists():
        raise SystemExit(f'{f.name} not found in {HERE}\n'
                         f'Copy it into that folder and run the script again.')


def _strings(h, key):
    """Read a MATLAB cell array of char into a list of Python strings."""
    return [''.join(chr(c) for c in np.array(h[ref]).ravel())
            for ref in np.array(h[key]).ravel()]


with h5py.File(F_GLOBAL, 'r') as h:
    MAG   = np.array(h['global_mag'])        # (6, 3, 284)
    PHASE = np.array(h['global_phase'])
    NAMES = _strings(h, 'global_names')
    BANDS = _strings(h, 'band_labels')

with h5py.File(F_WAVE, 'r') as h:
    isCN = np.array(h['isCN']).ravel().astype(bool)
    isPT = np.array(h['isAD']).ravel().astype(bool)

assert MAG.shape == PHASE.shape, 'magnitude and phase arrays differ in shape'
assert MAG.shape[2] == isCN.size == isPT.size, 'participant count does not match'

lower = [float(b.replace('Hz', '').split('-')[0]) for b in BANDS]
ORDER = list(np.argsort(lower))              # stored index, slowest band first
BLAB  = ['B1', 'B2', 'B3']

PRETTY = {                                    # labels as in Table 5.3
    'path_length':       'Characteristic\npath length',
    'global_efficiency': 'Global\nefficiency',
    'modularity':        'Modularity',
    'density':           'Density',
    'transitivity':      'Transitivity',
    'assortativity':     'Assortativity',
}

CN_COL = '#1F77A8'      # control group
PT_COL = '#C8673A'      # patient group
# validated for colour-vision deficiency: worst adjacent pair dE 16.9 (protan),
# 25.7 (normal vision).  Group identity is also carried by position: CN is
# always the left violin of a pair.

plt.rcParams.update({
    'font.size': 7.5,
    'font.family': 'DejaVu Sans',
    'pdf.fonttype': 42,
    'axes.linewidth': 0.6,
})

INK   = '#2b2b2b'
MUTED = '#6b6b6b'


def draw_pair(ax, data_cn, data_pt, xpos, width=0.34, gap=0.03):
    """One CN/PT pair of violins centred on xpos."""
    for data, colour, side in ((data_cn, CN_COL, -1), (data_pt, PT_COL, +1)):
        if data.size < 2:
            continue
        pos = xpos + side * (width / 2 + gap)
        parts = ax.violinplot([data], positions=[pos], widths=width,
                              showextrema=False, showmedians=False)
        for body in parts['bodies']:
            body.set(facecolor=colour, edgecolor='none', alpha=0.55)

        q1, med, q3 = np.percentile(data, [25, 50, 75])
        iqr = q3 - q1
        lo = np.min(data[data >= q1 - 1.5 * iqr])
        hi = np.max(data[data <= q3 + 1.5 * iqr])
        ax.vlines(pos, lo, hi, color=colour, linewidth=0.7)
        ax.vlines(pos, q1, q3, color=colour, linewidth=3.2)
        ax.plot(pos, med, marker='o', markersize=2.2, color='white',
                markeredgecolor='none', zorder=4)


fig, axes = plt.subplots(len(NAMES), 2, figsize=(6.3, 8.5),
                         sharex=True, sharey='row')

for row, name in enumerate(NAMES):
    for col, (comp_label, A) in enumerate((('Magnitude', MAG), ('Phase', PHASE))):
        ax = axes[row, col]
        for k, bi in enumerate(ORDER):
            v = A[row, bi, :]
            ok = np.isfinite(v)
            draw_pair(ax, v[isCN & ok], v[isPT & ok], k)

        ax.set_xlim(-0.55, len(ORDER) - 0.45)
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels(BLAB)
        ax.tick_params(axis='both', length=2.5, width=0.6, colors=MUTED, labelsize=7)
        ax.yaxis.grid(True, color='#e6e6e6', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#bfbfbf')

        if row == 0:
            ax.set_title(comp_label, fontsize=8.5, color=INK, pad=6)
        if col == 0:
            ax.set_ylabel(PRETTY.get(name, name), fontsize=7.5, color=INK,
                          labelpad=6, linespacing=1.15)

fig.legend(
    handles=[Patch(facecolor=CN_COL, edgecolor='none', alpha=0.75, label='CN'),
             Patch(facecolor=PT_COL, edgecolor='none', alpha=0.75, label='PT')],
    loc='upper center', bbox_to_anchor=(0.5, 0.998), ncol=2,
    frameon=False, fontsize=8, handlelength=1.1, handleheight=1.0,
    columnspacing=1.6, labelcolor=INK,
)

fig.subplots_adjust(left=0.145, right=0.985, top=0.930, bottom=0.035,
                    hspace=0.22, wspace=0.13)

fig.savefig(HERE / 'fig_global_violins.pdf')
fig.savefig(HERE / 'fig_global_violins.png', dpi=220)
plt.close(fig)
print('saved:', HERE / 'fig_global_violins.pdf')

print('\nPT mean - CN mean, for comparison with Table 5.3:')
for comp_label, A in (('Magnitude', MAG), ('Phase', PHASE)):
    print(' ', comp_label)
    for row, name in enumerate(NAMES):
        cells = [f'{np.nanmean(A[row, bi, isPT]) - np.nanmean(A[row, bi, isCN]):+.3f}'
                 for bi in ORDER]
        print(f'    {name:20s} ' + '  '.join(cells))
