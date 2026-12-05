# -*- coding: utf-8 -*-
"""Figure 2.4: the magnitude and phase scalograms of one parcel of one participant.

This is the Chapter 2 figure (fig_scalograms.pdf). It is regenerated here
because the earlier version drew the band boundaries at the wrong
frequencies. The correct boundaries are 0.0193 Hz and 0.0386 Hz, the
geometric midpoints between the outermost scales of neighbouring bands.

How to run it (Windows, macOS or Linux)
---------------------------------------
1. Put this script in a folder together with the data files listed below.
2. Install the packages once:   pip install numpy scipy h5py matplotlib
3. Run it:                      python make_scalogram_figure.py

The figure is written, as PDF and PNG, into a sub-folder called "figures"
next to this script. Copy fig_scalograms.pdf into chapters/figures/ of the
Overleaf project, replacing the old one.
"""

from pathlib import Path
import sys

HERE     = Path(__file__).resolve().parent
DATA_DIR = HERE                 # data files are expected next to this script
OUT_DIR  = HERE / "figures"
OUT_DIR.mkdir(exist_ok=True)

NEEDED = ['wavelet_summaries.mat', 'dataset_zohreh.mat']
_missing = [f for f in NEEDED if not (DATA_DIR / f).exists()]
if _missing:
    sys.exit("Missing data file(s) in " + str(DATA_DIR) + ":\n  "
             + "\n  ".join(_missing)
             + "\n\nPut them next to this script, or change DATA_DIR above.\n"
               "dataset_zohreh.mat is the file used by MakeConnectivityPhoto.py\n"
               "(variable 'timeseries', 284 x 192 x 100).")

def D(name):
    return str(DATA_DIR / name)

import h5py
import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans',
                     'pdf.fonttype': 42, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#52514e',
                     'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'axes.linewidth': 0.6})
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'

# ---------------------------------------------------------------- data
F = h5py.File(D('wavelet_summaries.mat'), 'r')
g = lambda k: np.array(F[k]).T
freqs  = g('freqs').ravel()                 # 31 scales, high -> low
ex_m   = g('example_mag')                   # 2 x 31 x 192 (CN, dementia)
ex_p   = g('example_phase')
subj   = int(g('repr').ravel()[0])          # MATLAB index of the CN example
parcel = int(g('example_parcel').item())    # MATLAB index of the parcel

TR, T = 3.0, ex_m.shape[2]
tt = np.arange(T) * TR

# band boundaries: geometric midpoints between adjacent scales
edges = [0.02, 0.04]                   # left-closed band boundaries (low to high)

# the raw time series of the same participant and the same parcel.
# dataset_zohreh.mat is read with scipy; if it was saved with -v7.3 it is an
# HDF5 file, scipy refuses it and h5py is used instead (axes come back reversed).
try:
    ts = np.asarray(sio.loadmat(D('dataset_zohreh.mat'))['timeseries'])
except NotImplementedError:
    with h5py.File(D('dataset_zohreh.mat'), 'r') as h:
        ts = np.array(h['timeseries'])
        ts = ts.transpose(np.arange(ts.ndim)[::-1])
if ts.shape[1:] != (T, 100):
    sys.exit(f"'timeseries' has shape {ts.shape}, expected (284, {T}, 100).")
x = np.asarray(ts[subj - 1, :, parcel - 1], dtype=float)    # MATLAB -> Python
x = (x - x.mean()) / x.std()

M, P = ex_m[0], ex_p[0]

# ---------------------------------------------------------------- figure
fig = plt.figure(figsize=(6.3, 5.0))
gs = fig.add_gridspec(3, 1, height_ratios=[0.62, 1, 1], hspace=0.42)

ax0 = fig.add_subplot(gs[0])
ax0.plot(tt, x, color='#2a78d6', lw=0.9)
ax0.set_xlim(0, tt[-1]); ax0.set_ylabel('BOLD\n(z-scored)', fontsize=7)
ax0.set_xlabel('time (s)', labelpad=1)
ax0.axhline(0, color=INK2, lw=0.5)
ax0.set_title('(a) Resting-state BOLD time series of the parcel',
              loc='left', fontsize=8, color=INK)

def scalo(ax, Z, cmap, vmin, vmax, title, cbar_label, ticks=None):
    im = ax.pcolormesh(tt, freqs, Z, cmap=cmap, vmin=vmin, vmax=vmax,
                       shading='nearest', rasterized=True)
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.02, 0.04, 0.08]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(['0.01', '0.02', '0.04', '0.08'])
    for e in edges:
        ax.axhline(e, ls='--', lw=0.8, color='white')
    tauc = np.sqrt(2) * (1 / freqs) / 1.033          # e-folding time, Torrence & Compo
    ax.plot(tauc, freqs, color='white', lw=0.8)
    ax.plot(tt[-1] - tauc, freqs, color='white', lw=0.8)
    ax.set_xlim(0, tt[-1])
    ax.set_ylabel('frequency (Hz)', fontsize=7)
    ax.set_xlabel('time (s)', labelpad=1)
    ax.set_title(title, loc='left', fontsize=8, color=INK)
    # ax.inset_axes, not mpl_toolkits inset_axes: the latter breaks under
    # bbox_inches='tight' on some matplotlib builds.
    cax = ax.inset_axes([1.015, 0.075, 0.025, 0.85])
    cb = fig.colorbar(im, cax=cax, ticks=ticks)
    cb.set_label(cbar_label, fontsize=7)
    cb.outline.set_visible(False)
    if ticks is not None:
        cb.ax.set_yticklabels(['−π', '0', 'π'])

scalo(fig.add_subplot(gs[1]), M, 'viridis', 0, np.percentile(M, 99.5),
      '(b) Magnitude scalogram $A(u,s)$', 'magnitude (a.u.)')
scalo(fig.add_subplot(gs[2]), P, 'twilight', -np.pi, np.pi,
      '(c) Phase scalogram $\\phi(u,s)$', 'phase (rad)',
      ticks=[-np.pi, 0, np.pi])

for ext, dpi in (('pdf', 300), ('png', 200)):
    fig.savefig(str(OUT_DIR / f'fig_scalograms.{ext}'), dpi=dpi,
                bbox_inches='tight', pad_inches=0.02)
plt.close(fig)
print(f'saved fig_scalograms  (participant {subj}, parcel {parcel})')
