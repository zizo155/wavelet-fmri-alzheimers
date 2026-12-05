"""
REMAINING THESIS NUMBERS
================================================================
Reproduces the values quoted in the thesis that are not covered by
Step5_GroupComparison_BCT.py or Check_GroupAvg_numbers.m:

  PART A  Demographics table (Chapter 4, Table 4.1)
  PART B  Binarised percentages (Section 5.1, last paragraph)
  PART C  Resolution-agreement statistics (Section 5.4)

INPUT   dataset_zohreh.csv
        BinPct7x7_matrices.mat            (Step 3 output, not -v7.3)
        BCT_features_global_7x7.mat       (-v7.3)
        BCT_features_global.mat           (-v7.3, 100-region version)

REQUIRES  numpy, scipy, h5py, statsmodels
================================================================
"""

import csv
import h5py
import numpy as np
import scipy.io as sio
from scipy import stats
from statsmodels.stats.multitest import multipletests

DATA_DIR = "."
F_LABELS = f"{DATA_DIR}/dataset_zohreh.csv"
F_BINPCT = f"{DATA_DIR}/BinPct7x7_matrices.mat"
F_GLOB_7 = f"{DATA_DIR}/BCT_features_global_7x7.mat"
F_GLOB_100 = f"{DATA_DIR}/BCT_features_global.mat"

BANDS = ["0.04-0.08", "0.02-0.04", "0.01-0.02"]


# ================================================================
# PART A - DEMOGRAPHICS  (Table 4.1)
# ================================================================
def part_a():
    print("=" * 64)
    print("PART A - DEMOGRAPHICS (Table 4.1)")
    print("=" * 64)

    rows = list(csv.DictReader(open(F_LABELS)))

    def num(r, key):
        try:
            return float(r[key])
        except (ValueError, KeyError):
            return np.nan

    groups = {
        "CN":       [r for r in rows if r["DX"] == "CN"],
        "MCI":      [r for r in rows if r["DX"] == "MCI"],
        "Dementia": [r for r in rows if r["DX"] == "Dementia"],
    }
    groups["Diseased"] = groups["MCI"] + groups["Dementia"]
    groups["Total"] = rows

    hdr = f"{'group':10s}{'n':>5s}{'age':>16s}{'F/M':>10s}{'educ':>15s}{'MMSE':>15s}{'CDR-SB':>15s}{'APOE4+':>9s}"
    print(hdr)

    for name, rs in groups.items():
        age = np.array([num(r, "Age_Visit") for r in rs])
        age = age[age > 0]                       # drop the invalid zero-age record
        edu = np.array([num(r, "PTEDUCAT") for r in rs])
        mms = np.array([num(r, "MMSE") for r in rs])
        cdr = np.array([num(r, "CDRSB") for r in rs])
        apo = np.array([num(r, "APOE4") for r in rs])

        n_f = sum(1 for r in rs if r["PTGENDER"] == "Female")
        n_m = sum(1 for r in rs if r["PTGENDER"] == "Male")
        apo_valid = ~np.isnan(apo)

        print(f"{name:10s}{len(rs):>5d}"
              f"{np.nanmean(age):>9.1f}+-{np.nanstd(age, ddof=1):<6.1f}"
              f"{n_f:>5d}/{n_m:<4d}"
              f"{np.nanmean(edu):>8.1f}+-{np.nanstd(edu, ddof=1):<6.1f}"
              f"{np.nanmean(mms):>8.1f}+-{np.nanstd(mms, ddof=1):<6.1f}"
              f"{np.nanmean(cdr):>8.1f}+-{np.nanstd(cdr, ddof=1):<6.1f}"
              f"{100 * (apo[apo_valid] > 0).mean():>8.1f}%")

    n_zero = sum(1 for r in rows if num(r, "Age_Visit") == 0)
    n_smc = sum(1 for r in rows if r["DX"] == "CN" and r["DX.bl"] == "SMC")
    print(f"\n  records with Age_Visit = 0 (excluded from age): {n_zero}")
    print(f"  CN subjects whose baseline diagnosis is SMC:    {n_smc}")


# ================================================================
# PART B - BINARISED PERCENTAGES  (Section 5.1)
# ================================================================
def part_b():
    print("\n" + "=" * 64)
    print("PART B - BINARISED PERCENTAGES (Section 5.1)")
    print("=" * 64)

    d = sio.loadmat(F_BINPCT, struct_as_record=False, squeeze_me=True)
    B = d["BinPct"]
    iu = np.triu_indices(7)                      # 28 unique elements

    print(f"{'type':10s}{'band':11s}{'CN pos %':>10s}{'AD pos %':>10s}{'AD-CN':>9s}")
    for ctype in ["magnitude", "phase"]:
        S = getattr(B, ctype)
        for b in range(3):
            cn = np.array(S.CN.pos[b])[iu].mean()
            ad = np.array(S.AD.pos[b])[iu].mean()
            print(f"{ctype:10s}{BANDS[b]:11s}{cn:10.1f}{ad:10.1f}{ad - cn:+9.1f}")


# ================================================================
# PART C - RESOLUTION AGREEMENT  (Section 5.4)
# ================================================================
def part_c():
    print("\n" + "=" * 64)
    print("PART C - RESOLUTION AGREEMENT (Section 5.4)")
    print("=" * 64)

    rows = list(csv.DictReader(open(F_LABELS)))
    dx = np.array([r["DX"] for r in rows])
    is_cn = dx == "CN"
    is_ad = (dx == "MCI") | (dx == "Dementia")

    def effects_and_pvals(path):
        ds, ps = [], []
        with h5py.File(path, "r") as h:
            for key in ["global_mag", "global_phase"]:
                G = h[key][:]                    # (6 measures, 3 bands, N subj)
                for m in range(6):
                    for b in range(3):
                        x, y = G[m, b, is_cn], G[m, b, is_ad]
                        t, p = stats.ttest_ind(x, y, equal_var=False)
                        pooled = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
                        ds.append((y.mean() - x.mean()) / pooled)
                        ps.append(1.0 if np.isnan(p) else p)
        return np.array(ds), np.array(ps)

    d7, p7 = effects_and_pvals(F_GLOB_7)
    d100, p100 = effects_and_pvals(F_GLOB_100)

    r, p_r = stats.pearsonr(d100, d7)
    same_sign = int(np.sum(np.sign(d100) == np.sign(d7)))
    slope, intercept = np.polyfit(d100, d7, 1)

    n7 = int(multipletests(p7, alpha=0.05, method="fdr_bh")[0].sum())
    n100 = int(multipletests(p100, alpha=0.05, method="fdr_bh")[0].sum())

    print(f"  correlation of effect sizes  r = {r:.3f}  (p = {p_r:.2g})")
    print(f"  comparisons agreeing in sign : {same_sign} / {len(d7)}")
    print(f"  regression slope             : {slope:.2f}")
    print(f"  mean |d|  7-network graphs   : {np.abs(d7).mean():.3f}")
    print(f"  mean |d|  100-region graphs  : {np.abs(d100).mean():.3f}")
    print(f"  surviving FDR  7-network     : {n7} / 36")
    print(f"  surviving FDR  100-region    : {n100} / 36")

    print("\n  comparisons whose sign DIFFERS between resolutions:")
    names = ["path_length", "global_efficiency", "modularity",
             "density", "transitivity", "assortativity"]
    k = 0
    for ctype in ["magnitude", "phase"]:
        for m in range(6):
            for b in range(3):
                if np.sign(d100[k]) != np.sign(d7[k]):
                    print(f"     {ctype:10s} {names[m]:18s} {BANDS[b]:10s} "
                          f"d100={d100[k]:+.2f}  d7={d7[k]:+.2f}")
                k += 1


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    print("\n========== DONE ==========")