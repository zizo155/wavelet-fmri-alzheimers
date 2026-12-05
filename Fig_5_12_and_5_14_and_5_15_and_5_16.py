# -*- coding: utf-8 -*-
"""Figures for the revised Section 5.5, following the suggestions of 10 October.

Four new figures, all built from the same classification result files as the
existing ones (classification_results_*_standard.json):

  fig_cls_heatmap_measures        every model, component and band for the six
                                  individual nodal measures - the counterpart
                                  of fig_cls_heatmap, which covers the four
                                  feature sets
  fig_cls_cv_featuresets_bymodel  one panel per feature set; inside each panel
                                  the three bands for magnitude and for phase,
                                  with one bar per model, coloured by model
  fig_cls_cv_measures_bymodel     the same, one panel per nodal measure
  fig_cls_confusion_four          the confusion matrices without the
                                  single-measure panel, which now belongs to
                                  the section on individual nodal measures

Run from the directory holding the JSON files and data.py; output goes to figs/.
"""
exec(open('data.py').read())

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

plt.rcParams.update({
    'font.size': 8, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#52514e', 'axes.labelcolor': '#0b0b0b',
    'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.linewidth': 0.6,
})
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'

MODELS = ['LogReg', 'SVM', 'RandomForest', 'XGBoost', 'MLP']
SHORT  = {'LogReg': 'LR', 'SVM': 'SVM', 'RandomForest': 'RF',
          'XGBoost': 'XGB', 'MLP': 'MLP'}
COL    = {'LogReg': '#2a78d6', 'SVM': '#eb6834', 'RandomForest': '#1baf7a',
          'XGBoost': '#eda100', 'MLP': '#e87ba4'}
FS4    = ['Parcel level', 'Network level', 'Global graph', 'Nodal graph']
NF     = {'Parcel level': '4,950', 'Network level': '28',
          'Global graph': '6', 'Nodal graph': '600'}
MEAS   = ['degree', 'strength', 'clustering', 'betweenness',
          'eigenvector', 'participation']
BANDS  = ['B1', 'B2', 'B3']
DIV = LinearSegmentedColormap.from_list(
    'd', [(0, '#b5461f'), (0.25, '#eb6834'), (0.5, '#f3f2ee'),
          (0.75, '#2a78d6'), (1, '#154a8a')])
BA    = 'test_balanced_accuracy'
CV    = 'cv_balanced_accuracy_mean'
CVSD  = 'cv_balanced_accuracy_std'


def save(f, n):
    f.savefig(f'figs/{n}.pdf', bbox_inches='tight', pad_inches=0.02)
    f.savefig(f'figs/{n}.png', dpi=200, bbox_inches='tight', pad_inches=0.02)
    plt.close(f)


# ---------------------------------------------------------------------------
# 1. heatmap of the 180 single-measure configurations
# ---------------------------------------------------------------------------
sub  = df[df.fskey == 'bymetric']
cols = [(mt, c, b) for mt in MEAS for c in ['magnitude', 'phase'] for b in BANDS]
M = np.array([[sub[(sub.measure == mt) & (sub.comp == c) &
                   (sub.band == b) & (sub.model == m)][BA].iloc[0]
               for (mt, c, b) in cols] for m in MODELS])

f, ax = plt.subplots(1, 1, figsize=(6.3, 2.75))
im = ax.imshow(M, cmap=DIV, vmin=0.3, vmax=0.7, aspect='auto')
for j in range(M.shape[1]):
    top = M[:, j].max()
    for r in range(len(MODELS)):
        v = M[r, j]
        ax.text(j, r, f'{v:.2f}'[1:], ha='center', va='center', fontsize=4.4,
                color=('white' if v > 0.64 or v < 0.36 else INK),
                fontweight=('bold' if v == top else 'normal'))
    for r in np.where(M[:, j] == top)[0]:
        ax.add_patch(Rectangle((j - .5, r - .5), 1, 1, fill=False, ec=INK, lw=0.8))

ax.set_yticks(range(len(MODELS)))
ax.set_yticklabels([MODELNAME[m] for m in MODELS])
ax.set_xticks(range(len(cols)))
ax.set_xticklabels([b for (_, _, b) in cols], fontsize=4.8)
for k in range(1, len(MEAS)):
    ax.axvline(6 * k - .5, color='white', lw=3)
for k in range(len(MEAS)):
    ax.axvline(6 * k + 2.5, color='white', lw=1)
    ax.text(6 * k + 2.5, -1.45, MEAS[k], ha='center', fontsize=7,
            fontweight='bold', color=INK)
    ax.text(6 * k + 1, -0.85, 'magn.', ha='center', fontsize=5.6, color=INK2)
    ax.text(6 * k + 4, -0.85, 'phase', ha='center', fontsize=5.6, color=INK2)
ax.tick_params(length=0)
[s.set_visible(False) for s in ax.spines.values()]
ax.set_title('Every model, component and band, for the six nodal measures '
             'classified individually', loc='left', fontsize=8, pad=42, color=INK)
cb = f.colorbar(im, ax=ax, orientation='vertical', fraction=0.025, pad=0.02,
                ticks=[0.3, 0.4, 0.5, 0.6, 0.7])
cb.set_label('test balanced accuracy (chance = 0.5)', fontsize=7)
cb.outline.set_visible(False)
save(f, 'fig_cls_heatmap_measures')
print('heatmap of the single measures: ok')


# ---------------------------------------------------------------------------
# 2 and 3. one panel per representation, one bar per model
# ---------------------------------------------------------------------------
def panelfig(kind, name, height):
    """kind 'fs': one row per feature set; kind 'measure': one per nodal measure."""
    cats = FS4 if kind == 'fs' else MEAS
    f, axs = plt.subplots(len(cats), 2, figsize=(6.3, height),
                          sharex=True, sharey=True)
    w = 0.8 / len(MODELS)
    for r, cat in enumerate(cats):
        pool = (df[df.fs == cat] if kind == 'fs'
                else df[(df.fskey == 'bymetric') & (df.measure == cat)])
        for c, comp in enumerate(['magnitude', 'phase']):
            ax = axs[r, c]
            for k, m in enumerate(MODELS):
                vals, errs = [], []
                for b in BANDS:
                    s = pool[(pool.comp == comp) & (pool.band == b) &
                             (pool.model == m)]
                    vals.append(s[CV].iloc[0])
                    errs.append(s[CVSD].iloc[0])
                x = np.arange(3) + (k - (len(MODELS) - 1) / 2) * w
                ax.bar(x, [v - 0.3 for v in vals], bottom=0.3, width=w * 0.84,
                       color=COL[m], zorder=3,
                       label=SHORT[m] if (r == 0 and c == 0) else None)
                ax.errorbar(x, vals, yerr=errs, fmt='none', ecolor=INK,
                            elinewidth=0.5, capsize=1.0, zorder=4)
            ax.axhline(0.5, ls='--', lw=0.7, color=INK2, zorder=2)
            ax.set_xticks(range(3))
            ax.set_xticklabels(BANDS, fontsize=7)
            ax.set_ylim(0.3, 0.88)
            ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8])
            ax.tick_params(labelsize=6.5)
            ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
            if r == 0:
                ax.set_title(comp, fontsize=8.5, color=INK, pad=6)
            if c == 0:
                lab = cat if kind == 'measure' else f'{cat}\n({NF[cat]} features)'
                ax.set_ylabel(lab, fontsize=7, color=INK, labelpad=6,
                              linespacing=1.2)
    h, l = axs[0, 0].get_legend_handles_labels()
    f.legend(h, l, loc='lower center', ncol=len(MODELS), frameon=False,
             fontsize=7, bbox_to_anchor=(0.5, 0.004), handlelength=1.1,
             columnspacing=1.6)
    f.supylabel('cross-validated balanced accuracy', fontsize=8, x=0.005)
    f.subplots_adjust(left=0.17, right=0.99, top=0.955, bottom=0.065,
                      hspace=0.18, wspace=0.07)
    save(f, name)
    print(name, 'ok')


panelfig('fs', 'fig_cls_cv_featuresets_bymodel', 6.4)
panelfig('measure', 'fig_cls_cv_measures_bymodel', 8.6)


# ---------------------------------------------------------------------------
# 4. confusion matrices without the single-measure panel
# ---------------------------------------------------------------------------
best = {}
for fs in FS4:
    s = df[df.fs == fs]
    i = s[BA].idxmax()
    best[fs] = s.loc[i]

f, axs = plt.subplots(1, len(FS4), figsize=(6.3, 1.72))
for ax, fs in zip(axs, FS4):
    r = best[fs]
    C = np.array([[r.TN, r.FP], [r.FN, r.TP]], float)
    frac = C / C.sum(axis=1, keepdims=True)
    ax.imshow(frac, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i - 0.13, f'{int(C[i, j])}', ha='center', va='center',
                    fontsize=8, color=('white' if frac[i, j] > 0.55 else INK))
            ax.text(j, i + 0.22, f'{frac[i, j]*100:.0f}\\%'.replace('\\', ''),
                    ha='center', va='center', fontsize=6,
                    color=('white' if frac[i, j] > 0.55 else INK2))
    ax.set_xticks([0, 1]); ax.set_xticklabels(['CN', 'PT'], fontsize=6.5)
    ax.set_yticks([0, 1]); ax.set_yticklabels(['CN', 'PT'], fontsize=6.5)
    ax.tick_params(length=0)
    [s.set_visible(False) for s in ax.spines.values()]
    comp = 'magn.' if r.comp == 'magnitude' else 'phase'
    ax.set_title(f'{fs}\n{comp}, {r.band}, {SHORT[r.model]}\nBA = {r[BA]:.3f}',
                 fontsize=6.6, color=INK, pad=4, linespacing=1.3)
axs[0].set_ylabel('true class', fontsize=7)
f.text(0.5, 0.005, 'predicted class', ha='center', fontsize=7, color=INK)
f.subplots_adjust(left=0.07, right=0.99, top=0.70, bottom=0.14, wspace=0.42)
save(f, 'fig_cls_confusion_four')
print('confusion without the single-measure panel: ok')


# ---------------------------------------------------------------------------
# hyperparameters of the best model of each nodal measure, for Section 5.5.5
# ---------------------------------------------------------------------------
print('\nBest model of each nodal measure (test balanced accuracy):')
for mt in MEAS:
    s = df[(df.fskey == 'bymetric') & (df.measure == mt)]
    r = s.loc[s[BA].idxmax()]
    print(f'  {mt:15s} {r.comp:9s} {r.band}  {SHORT[r.model]:4s} '
          f'BA={r[BA]:.3f}  cv={r[CV]:.3f}')
    for key in ('best_params', 'params', 'hyperparameters'):
        if key in r.index and isinstance(r[key], dict):
            print(f'      {r[key]}')
            break
