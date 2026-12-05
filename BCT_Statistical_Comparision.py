"""
Step 5 - STATISTICAL ANALYSIS
================================================================
Produces every d and q value reported in Chapter 5.

  (a) GLOBAL   : 6 measures x 3 bands x 2 types            =  36 tests
  (b) NODAL    : 6 measures x 3 bands x 2 types x 7 nodes  = 252 tests

For each test:
  - Welch two-sample t-test (unequal variances, unequal n)
  - Cohen's d with pooled SD, positive = higher in AD
  - Benjamini-Hochberg FDR correction, applied SEPARATELY to the
    global family and the nodal family

Writes two CSV files that can be checked against the thesis tables.

INPUT   BCT_features_global_7x7.mat
        BCT_features_perNode_7x7.mat
        dataset_zohreh.csv          (DX column: CN / MCI / Dementia)

NOTE    The .mat files are saved with -v7.3 (HDF5), so h5py is used
        rather than scipy.io.loadmat. h5py returns axes in REVERSED
        MATLAB order:
            MATLAB (subject, band, measure)  ->  h5py [measure, band, subject]

REQUIRES  numpy, scipy, h5py, statsmodels
================================================================
"""

import csv
import h5py
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ----------------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------------
DATA_DIR = "."
OUT_DIR = "."

F_GLOBAL = f"{DATA_DIR}/BCT_features_global_7x7.mat"
F_NODAL = f"{DATA_DIR}/BCT_features_perNode_7x7.mat"
F_LABELS = f"{DATA_DIR}/dataset_zohreh.csv"

GLOBAL_NAMES = ["path_length", "global_efficiency", "modularity",
                "density", "transitivity", "assortativity"]
NODAL_NAMES = ["degree", "strength", "clustering", "betweenness",
               "eigenvector", "participation"]
NET_NAMES = ["Visual", "SomatoMotor", "DorsAttn", "SalVentAttn",
             "Limbic", "Control", "Default"]
BANDS = ["0.04-0.08", "0.02-0.04", "0.01-0.02"]

ALPHA = 0.05


# ----------------------------------------------------------------
# 2. GROUP MASKS  (AD = MCI + Dementia, from the DX column)
# ----------------------------------------------------------------
def load_group_masks(csv_path):
    rows = list(csv.DictReader(open(csv_path)))
    dx = np.array([r["DX"] for r in rows])
    is_cn = dx == "CN"
    is_ad = (dx == "MCI") | (dx == "Dementia")
    print(f"CN: {is_cn.sum()} | AD: {is_ad.sum()} | total: {len(rows)}")
    return is_cn, is_ad


# ----------------------------------------------------------------
# 3. ONE COMPARISON
# ----------------------------------------------------------------
def compare(x, y):
    """x = CN values, y = AD values. Returns (mean_cn, sd_cn, mean_ad, sd_ad, t, d, p)."""
    if x.std() == 0 and y.std() == 0:
        # degenerate measure - no variance in either group
        return x.mean(), 0.0, y.mean(), 0.0, 0.0, 0.0, 1.0
    t, p = stats.ttest_ind(x, y, equal_var=False)      # Welch
    pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    d = (y.mean() - x.mean()) / pooled                 # positive = higher in AD
    if np.isnan(p):
        p, d = 1.0, 0.0
    return (x.mean(), x.std(ddof=1), y.mean(), y.std(ddof=1), t, d, p)


# ----------------------------------------------------------------
# 4. GLOBAL FAMILY  (36 tests)
# ----------------------------------------------------------------
def run_global(is_cn, is_ad):
    rows = []
    with h5py.File(F_GLOBAL, "r") as h:
        for key, ctype in [("global_mag", "magnitude"), ("global_phase", "phase")]:
            G = h[key][:]                              # (6 measures, 3 bands, N subj)
            for m in range(6):
                for b in range(3):
                    res = compare(G[m, b, is_cn], G[m, b, is_ad])
                    rows.append([ctype, GLOBAL_NAMES[m], BANDS[b], *res])

    pvals = [r[-1] for r in rows]
    reject, qvals, _, _ = multipletests(pvals, alpha=ALPHA, method="fdr_bh")
    for r, q, rej in zip(rows, qvals, reject):
        r.extend([q, "yes" if rej else "no"])

    print(f"\nGLOBAL: {len(rows)} tests, {int(reject.sum())} survive FDR q<{ALPHA}")
    for r in sorted([r for r in rows if r[-1] == "yes"], key=lambda z: z[-2]):
        print(f"   {r[0]:10s} {r[1]:18s} {r[2]:10s} "
              f"CN={r[3]:7.3f} AD={r[5]:7.3f} d={r[8]:+.2f} q={r[9]:.4f}")
    return rows


# ----------------------------------------------------------------
# 5. NODAL FAMILY  (252 tests)
# ----------------------------------------------------------------
def run_nodal(is_cn, is_ad):
    rows = []
    with h5py.File(F_NODAL, "r") as h:
        for key, ctype in [("local_mag", "magnitude"), ("local_phase", "phase")]:
            L = h[key][:]                              # (7 nodes, 6 meas, 3 bands, N)
            for m in range(6):
                for b in range(3):
                    for nd in range(7):
                        res = compare(L[nd, m, b, is_cn], L[nd, m, b, is_ad])
                        rows.append([ctype, NODAL_NAMES[m], BANDS[b],
                                     NET_NAMES[nd], *res])

    pvals = [r[-1] for r in rows]
    reject, qvals, _, _ = multipletests(pvals, alpha=ALPHA, method="fdr_bh")
    for r, q, rej in zip(rows, qvals, reject):
        r.extend([q, "yes" if rej else "no"])

    print(f"\nNODAL: {len(rows)} tests, {int(reject.sum())} survive FDR q<{ALPHA}")
    for r in sorted([r for r in rows if r[-1] == "yes"], key=lambda z: z[-2]):
        print(f"   {r[0]:10s} {r[1]:14s} {r[3]:12s} {r[2]:10s} "
              f"CN={r[4]:.4f} AD={r[6]:.4f} d={r[9]:+.2f} q={r[10]:.4f}")
    return rows


# ----------------------------------------------------------------
# 6. MAIN
# ----------------------------------------------------------------
if __name__ == "__main__":
    is_cn, is_ad = load_group_masks(F_LABELS)

    g_rows = run_global(is_cn, is_ad)
    n_rows = run_nodal(is_cn, is_ad)

    g_header = ["type", "measure", "band", "mean_CN", "sd_CN",
                "mean_AD", "sd_AD", "t", "cohens_d", "p", "q", "survives_FDR"]
    n_header = ["type", "measure", "band", "network", "mean_CN", "sd_CN",
                "mean_AD", "sd_AD", "t", "cohens_d", "p", "q", "survives_FDR"]

    for path, header, rows in [(f"{OUT_DIR}/stats_global.csv", g_header, g_rows),
                               (f"{OUT_DIR}/stats_nodal.csv", n_header, n_rows)]:
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        print(f"\nSaved: {path}")

    print("\n========== STEP 5 DONE ==========")