"""
Step 5 - THESIS FIGURES
================================================================
Generates the two figures for the Results chapter:

  Fig. A  fig_magnitude_phase_dissociation.{pdf,png}
          CN-AD effect size (Cohen's d) for the 6 global BCT
          measures, magnitude vs phase, one panel per frequency band.
          Computed on the 7x7 network graphs.

  Fig. B  fig_resolution_agreement.{pdf,png}
          Effect size at 100 regions vs effect size at 7 networks,
          all 36 global tests. Shows that the reduction preserves
          the group effect.

INPUT   BCT_features_global_7x7.mat   (global_mag, global_phase)
        BCT_features_global.mat       (100-region version)
        dataset_zohreh.csv            (DX column)

NOTE    The .mat files are saved with -v7.3, i.e. HDF5, so they are
        read with h5py rather than scipy.io.loadmat. h5py returns the
        axes in REVERSED MATLAB order:
            MATLAB (subject, band, measure) -> h5py [measure, band, subject]

REQUIRES  numpy, scipy, h5py, matplotlib
================================================================
"""

import csv
import h5py
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")            # no display needed
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ----------------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------------
DATA_DIR = "."                   # folder holding the .mat / .csv files
OUT_DIR = "."                    # where the figures are written

F_GLOBAL_7X7 = f"{DATA_DIR}/BCT_features_global_7x7.mat"
F_GLOBAL_100 = f"{DATA_DIR}/BCT_features_global.mat"
F_LABELS = f"{DATA_DIR}/dataset_zohreh.csv"

GLOBAL_NAMES = ["Path length", "Global efficiency", "Modularity",
                "Density", "Transitivity", "Assortativity"]
BAND_LABELS = ["0.04\u20130.08 Hz", "0.02\u20130.04 Hz", "0.01\u20130.02 Hz"]

C_MAG = "#B5432F"                # magnitude - red
C_PHA = "#2E5E8A"                # phase     - blue

plt.rcParams.update({
    "font.family": "serif",      # matches the mathptmx body text
    "font.size": 9,
    "axes.linewidth": 0.8,
})


# ----------------------------------------------------------------
# 2. GROUP MASKS  (AD = MCI + Dementia, as in every other step)
# ----------------------------------------------------------------
def load_group_masks(csv_path):
    rows = list(csv.DictReader(open(csv_path)))
    dx = np.array([r["DX"] for r in rows])
    is_cn = dx == "CN"
    is_ad = (dx == "MCI") | (dx == "Dementia")
    print(f"CN: {is_cn.sum()} | AD: {is_ad.sum()}")
    return is_cn, is_ad


# ----------------------------------------------------------------
# 3. COHEN'S d  (pooled SD, positive = higher in AD)
# ----------------------------------------------------------------
def cohens_d(G, measure, band, is_cn, is_ad):
    x = G[measure, band, is_cn]
    y = G[measure, band, is_ad]
    pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return (y.mean() - x.mean()) / pooled


def effect_matrix(mat_path, is_cn, is_ad):
    """Return {('mag'|'phase', measure, band): d} for one .mat file."""
    out = {}
    with h5py.File(mat_path, "r") as h:
        for key, tag in [("global_mag", "mag"), ("global_phase", "phase")]:
            G = h[key][:]                       # (6 measures, 3 bands, N subj)
            for m in range(6):
                for b in range(3):
                    out[(tag, m, b)] = cohens_d(G, m, b, is_cn, is_ad)
    return out


# ----------------------------------------------------------------
# 4. FIGURE A - magnitude / phase dissociation
# ----------------------------------------------------------------
def figure_dissociation(d7, out_stem):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6))
    ypos = np.arange(6)
    bar_h = 0.38

    for b, ax in enumerate(axes):
        d_mag = [d7[("mag", m, b)] for m in range(6)]
        d_pha = [d7[("phase", m, b)] for m in range(6)]

        ax.barh(ypos - bar_h / 2, d_mag, height=bar_h,
                color=C_MAG, label="Magnitude", zorder=3)
        ax.barh(ypos + bar_h / 2, d_pha, height=bar_h,
                color=C_PHA, label="Phase", zorder=3)

        # small-effect reference lines at d = +-0.2
        for v in (-0.2, 0.2):
            ax.axvline(v, c="#e2e2e2", lw=0.7, ls="--", zorder=1)
        ax.axvline(0, c="#444", lw=0.9, zorder=4)

        ax.set_yticks(ypos)
        ax.set_yticklabels(GLOBAL_NAMES if b == 0 else [], fontsize=8.5)
        ax.invert_yaxis()                       # first measure at the top
        ax.set_xlim(-0.55, 0.55)
        ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4])
        ax.set_title(BAND_LABELS[b], fontsize=9.5, pad=6)
        ax.set_xlabel(r"Effect size $d$  (AD $-$ CN)", fontsize=8.5)

        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)

    axes[0].legend(fontsize=8, frameon=False, loc="lower left",
                   bbox_to_anchor=(0.0, -0.02))
    fig.suptitle("Opposite direction of the AD effect for magnitude "
                 "and phase connectivity", fontsize=10.5)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(f"{out_stem}.pdf", dpi=300)
    plt.savefig(f"{out_stem}.png", dpi=200)
    plt.close()
    print(f"Saved: {out_stem}.pdf / .png")


# ----------------------------------------------------------------
# 5. FIGURE B - agreement between the two resolutions
# ----------------------------------------------------------------
def figure_agreement(d100, d7, out_stem):
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    markers = ["o", "s", "^"]                   # one per band
    xs_all, ys_all = [], []

    for tag, colour in [("mag", C_MAG), ("phase", C_PHA)]:
        for m in range(6):
            for b in range(3):
                x, y = d100[(tag, m, b)], d7[(tag, m, b)]
                ax.scatter(x, y, s=34, c=colour, marker=markers[b],
                           edgecolors="white", linewidths=0.6,
                           alpha=0.9, zorder=3)
                xs_all.append(x)
                ys_all.append(y)

    xs_all, ys_all = np.array(xs_all), np.array(ys_all)
    r, _ = stats.pearsonr(xs_all, ys_all)
    same_sign = int(np.sum(np.sign(xs_all) == np.sign(ys_all)))
    slope, intercept = np.polyfit(xs_all, ys_all, 1)

    lim = 0.62
    grid = np.linspace(-lim, lim, 10)
    ax.plot([-lim, lim], [-lim, lim], ls=":", c="#999", lw=0.9, zorder=1)
    ax.plot(grid, slope * grid + intercept, c="#333", lw=1.2, zorder=2)
    ax.axhline(0, c="#ccc", lw=0.7, zorder=0)
    ax.axvline(0, c="#ccc", lw=0.7, zorder=0)

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Effect size $d$ \u2014 100-region graphs")
    ax.set_ylabel("Effect size $d$ \u2014 7-network graphs")
    ax.set_title("Agreement between resolutions", fontsize=10, pad=8)
    ax.text(0.04, 0.94, f"$r$ = {r:.2f}\n{same_sign}/36 same sign",
            transform=ax.transAxes, va="top", fontsize=8.5,
            bbox=dict(fc="white", ec="#ddd", boxstyle="round,pad=0.4"))

    legend = [Line2D([], [], marker="o", ls="", c=C_MAG, label="Magnitude"),
              Line2D([], [], marker="o", ls="", c=C_PHA, label="Phase"),
              Line2D([], [], marker="o", ls="", c="#888", label=BAND_LABELS[0]),
              Line2D([], [], marker="s", ls="", c="#888", label=BAND_LABELS[1]),
              Line2D([], [], marker="^", ls="", c="#888", label=BAND_LABELS[2])]
    ax.legend(handles=legend, fontsize=7.2, loc="lower right", frameon=False)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{out_stem}.pdf", dpi=300)
    plt.savefig(f"{out_stem}.png", dpi=200)
    plt.close()
    print(f"Saved: {out_stem}.pdf / .png   (r = {r:.3f}, slope = {slope:.2f})")


# ----------------------------------------------------------------
# 6. MAIN
# ----------------------------------------------------------------
if __name__ == "__main__":
    is_cn, is_ad = load_group_masks(F_LABELS)

    d7 = effect_matrix(F_GLOBAL_7X7, is_cn, is_ad)
    d100 = effect_matrix(F_GLOBAL_100, is_cn, is_ad)

    figure_dissociation(d7, f"{OUT_DIR}/fig_magnitude_phase_dissociation")
    figure_agreement(d100, d7, f"{OUT_DIR}/fig_resolution_agreement")

    print("\n========== FIGURES DONE ==========")