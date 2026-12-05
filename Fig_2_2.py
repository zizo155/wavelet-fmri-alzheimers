"""
CONNECTIVITY ILLUSTRATION FIGURE (Chapter 2)
================================================================
Shows how functional connectivity is obtained from BOLD time
series, using the actual thesis data.

  (a) three parcel time series from one participant, 192 time
      points acquired at TR = 3 s
  (b) scatter plots of the pairs, with the Pearson correlation
  (c) the resulting 100 x 100 connectivity matrix for that subject

INPUT   dataset_zohreh.mat   (variable: timeseries, 284 x 192 x 100)
================================================================
"""

import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = "data/dataset_zohreh.mat"  # not included: ADNI-derived, see README
SUBJECT = 0
TR = 3.0

# parcel pairs chosen from the data: strongly positive, and near zero
P_HI = (14, 65)
P_LO = (14, 31)

C_A, C_B, C_C = "#B5432F", "#2E5E8A", "#5F8A3E"

plt.rcParams.update({"font.family": "serif", "font.size": 9,
                     "axes.linewidth": 0.8})

X = sio.loadmat(DATA)["timeseries"][SUBJECT]        # 192 x 100
n_t, n_roi = X.shape
t = np.arange(n_t) * TR
print(f"{n_t} time points, {n_roi} parcels, TR = {TR} s")


def z(x):
    return (x - x.mean()) / x.std()


fig = plt.figure(figsize=(9.6, 5.6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0],
                      width_ratios=[1, 1, 1.15], hspace=0.45, wspace=0.35)

# ---- (a) three time series, spanning the top row ----
ax = fig.add_subplot(gs[0, :])
for roi, col, off, lab in [(P_HI[0], C_A, 6, f"parcel {P_HI[0]+1}"),
                           (P_HI[1], C_B, 3, f"parcel {P_HI[1]+1}"),
                           (P_LO[1], C_C, 0, f"parcel {P_LO[1]+1}")]:
    ax.plot(t, z(X[:, roi]) + off, color=col, lw=1.0, label=lab)
ax.set_xlim(t[0], t[-1])
ax.set_xlabel("time (s)")
ax.set_ylabel("BOLD (z-scored, offset)")
ax.set_yticks([])
ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper right")
ax.set_title(f"(a)  resting-state BOLD time series, {n_t} time points "
             f"at TR = {TR:.0f} s", fontsize=9.5)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)

# ---- (b) two scatter plots ----
for k, (pair, col, ttl) in enumerate([
        (P_HI, C_A, "(b)  strongly correlated pair"),
        (P_LO, C_C, "(c)  uncorrelated pair")]):
    axs = fig.add_subplot(gs[1, k])
    a, b = z(X[:, pair[0]]), z(X[:, pair[1]])
    r = np.corrcoef(a, b)[0, 1]
    axs.scatter(a, b, s=8, color=col, alpha=0.6, edgecolors="none")
    lim = 3.2
    xs = np.linspace(-lim, lim, 10)
    axs.plot(xs, np.polyval(np.polyfit(a, b, 1), xs), color="#333", lw=1.1)
    axs.set_xlim(-lim, lim)
    axs.set_ylim(-lim, lim)
    axs.set_aspect("equal")
    axs.set_xlabel(f"parcel {pair[0]+1}")
    axs.set_ylabel(f"parcel {pair[1]+1}")
    axs.set_title(ttl, fontsize=9.5)
    axs.text(0.05, 0.93, f"$r = {r:+.2f}$", transform=axs.transAxes,
             fontsize=9, va="top",
             bbox=dict(fc="white", ec="#ddd", boxstyle="round,pad=0.3"))
    for side in ("top", "right"):
        axs.spines[side].set_visible(False)

# ---- (d) the full connectivity matrix ----
axm = fig.add_subplot(gs[1, 2])
C = np.corrcoef(X.T)
im = axm.imshow(C, cmap="jet", vmin=-1, vmax=1)
axm.set_xlabel("parcel")
axm.set_ylabel("parcel")
axm.set_title(r"(d)  connectivity matrix, $100 \times 100$", fontsize=9.5)
fig.colorbar(im, ax=axm, fraction=0.046, pad=0.04, ticks=[-1, 0, 1])

fig.savefig("fig_connectivity_from_bold.pdf", dpi=300, bbox_inches="tight")
fig.savefig("fig_connectivity_from_bold.png", dpi=200, bbox_inches="tight")
print("saved fig_connectivity_from_bold")
