# -*- coding: utf-8 -*-
"""Figure 4.1 - the analysis pipeline.

Top row: rs-fMRI -> parcellation -> CWT -> magnitude and phase -> 31 scales -> 3 bands
Then:    the 100x100 matrix is the hub. The 7x7 matrix is obtained from it by
         averaging within networks, and the graph measures are computed from BOTH
         matrices (the sets given to the classifier come from the 100x100).
Bottom:  all three descriptions feed the classification.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})

INK, EDGE = '#0b0b0b', '#52514e'
BLUE, GREEN, AMBER = '#dce7f5', '#dcefe4', '#fbeedd'

fig, ax = plt.subplots(figsize=(6.3, 4.3))
ax.set_xlim(-2, 102); ax.set_ylim(-2, 74); ax.axis('off')

def box(x, y, w, h, text, face, fs=7.4, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                 boxstyle='round,pad=0.6,rounding_size=1.4',
                 facecolor=face, edgecolor=EDGE, linewidth=0.7))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs,
            color=INK, linespacing=1.35, fontweight='bold' if bold else 'normal')
    return (x, y, w, h)

def arrow(p0, p1, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=9,
                 linewidth=0.8, color=EDGE, connectionstyle=f'arc3,rad={rad}',
                 shrinkA=0, shrinkB=0))

def line(p0, p1):
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=EDGE, linewidth=0.8)

# ---------------------------------------------------------------- top row
Y1, H1 = 62, 9.5
a = box(0.5,  Y1, 19.0, H1, 'resting-state fMRI\n$284$ participants', BLUE, fs=7.0)
b = box(22.0, Y1, 15.5, H1, 'Schaefer atlas\n$100$ parcels', BLUE, fs=7.0)
c = box(40.0, Y1, 18.0, H1, 'continuous\nwavelet transform', BLUE, fs=7.0)
d = box(60.5, Y1, 14.5, H1, 'magnitude\nand phase', BLUE, fs=7.0)
e = box(77.5, Y1, 22.0, H1, '$31$ scales\n$\\rightarrow$ B1, B2, B3', BLUE, fs=7.0)
for p, q in ((a, b), (b, c), (c, d), (d, e)):
    arrow((p[0]+p[2]+0.6, Y1+H1/2), (q[0]-0.6, Y1+H1/2))

# -------------------------------------------------- the two matrices
Y2, H2 = 42, 10.5
m1 = box(4.0,  Y2, 32.0, H2, '$100 \\times 100$\nconnectivity matrix', GREEN)
m2 = box(64.0, Y2, 32.0, H2, '$7 \\times 7$\nconnectivity matrix', GREEN)

# bands -> 100x100
xe = e[0] + e[2]/2
line((xe, Y1-0.6), (xe, Y2+H2+5.5))
line((xe, Y2+H2+5.5), (m1[0]+m1[2]/2, Y2+H2+5.5))
arrow((m1[0]+m1[2]/2, Y2+H2+5.5), (m1[0]+m1[2]/2, Y2+H2+0.6))

# 100x100 -> 7x7, labelled
arrow((m1[0]+m1[2]+0.6, Y2+H2/2), (m2[0]-0.6, Y2+H2/2))
ax.text(50.0, Y2+H2/2+1.6, 'average within\nthe seven networks', ha='center',
        va='bottom', fontsize=6.3, color=EDGE, linespacing=1.25)

# -------------------------------------------------- graph measures
Y3, H3 = 23, 10.5
g = box(29.0, Y3, 42.0, H3, 'graph measures, nodal and global\ncomputed from the $100 \\times 100$ matrix', GREEN, fs=7.2)

# the 100x100 matrix alone -> graph measures
xc = m1[0] + m1[2]/2
line((xc, Y2-0.6), (xc, Y3+H3+4.0))
line((xc, Y3+H3+4.0), (g[0]+g[2]/2, Y3+H3+4.0))
arrow((g[0]+g[2]/2, Y3+H3+4.0), (g[0]+g[2]/2, Y3+H3+0.6))

# -------------------------------------------------- classification
Y4, H4 = 2.0, 10.0
cls = box(28.0, Y4, 44.0, H4, 'classification\nCN vs PT', AMBER, fs=8.2, bold=True)

# all three descriptions feed the classifier: matrices down the outside, graph straight down
BUS = Y4 + H4 + 4.5
for m, xe_, xo in ((m1, m1[0], 0.8), (m2, m2[0]+m2[2], 99.2)):
    ym = Y2 + H2/2
    line((xe_ - 0.6 if xo < 50 else xe_ + 0.6, ym), (xo, ym))
    line((xo, ym), (xo, BUS))
    line((xo, BUS), (cls[0]+cls[2]/2, BUS))
line((g[0]+g[2]/2, Y3-0.6), (g[0]+g[2]/2, BUS))
arrow((cls[0]+cls[2]/2, BUS), (cls[0]+cls[2]/2, Y4+H4+0.6))

fig.savefig(OUT/'fig_workflow.pdf', bbox_inches='tight', pad_inches=0.14)
fig.savefig(OUT/'fig_workflow.png', dpi=220, bbox_inches='tight', pad_inches=0.14)
plt.close(fig)
print('saved fig_workflow')
