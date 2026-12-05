# wavelet-fmri-alzheimers
MSc thesis: multiscale wavelet-based network analysis of resting-state fMRI for Alzheimer's disease classification (MATLAB, Python, graph theory, ML)
# Multiscale Wavelet-Based Network Analysis of Resting-State fMRI for Alzheimer's Disease Classification

MSc thesis in Data Science, University of Verona (2026).
**Author:** Zohreh Taghibakhshi  ·  **Supervisor:** Prof. Ilaria Boscolo Galazzo  ·  **Co-supervisor:** Virginia Filippi

📄 Full thesis: [`thesis/Thesis_Zohreh_Taghibakhshi.pdf`](thesis/Thesis_Zohreh_Taghibakhshi.pdf)

---

## Summary

Resting-state fMRI signals were decomposed with a **complex Morlet continuous wavelet transform** to study brain connectivity separately for signal **magnitude** and **phase** across three frequency bands. Connectivity networks were analysed with **graph theory** and used as features for **machine-learning classification** of cognitively normal (CN) subjects versus subjects with cognitive impairment (MCI + Dementia).

**Main finding: a double dissociation.**
- **Magnitude** connectivity is *higher* in the impaired group (global efficiency ↑, transitivity ↑, characteristic path length ↓; Cohen's d ≈ +0.37–0.39, FDR-corrected).
- **Phase** connectivity is *lower* in the impaired group (density ↓, transitivity ↓; d ≈ −0.35–0.37), concentrated in the 0.04–0.08 Hz band.
- At parcel level, 59 nodal effects survive FDR correction (57 of them phase effects) in somatomotor, visual and default-mode networks.
- Results are not driven by age (group coefficients change < 2.5 % after adjustment).

## Data

- **284 participants** from the [Alzheimer's Disease Neuroimaging Initiative (ADNI)](https://adni.loni.usc.edu/): 191 CN, 93 MCI + Dementia.
- BOLD time series from **100 Schaefer parcels**, grouped into **7 functional networks**.

> ⚠️ **The data are not included in this repository.** ADNI data cannot be redistributed under the ADNI Data Use Agreement. Researchers can request access at [adni.loni.usc.edu](https://adni.loni.usc.edu/data-samples/access-data/). Scripts expect the input files in a local `data/` folder.

## Pipeline

![Wavelet filter bank](figures/fig_wav_filterbank.png)

1. **Continuous wavelet transform:** complex Morlet CWT (0.01–0.08 Hz, 10 voices per octave, 31 scales) of every parcel time series → magnitude and phase scalograms.
2. **Frequency bands:** scales averaged into three bands (intervals left-closed)
   - B1 (low) 0.01–0.02 Hz · B2 (medium) 0.02–0.04 Hz · B3 (high) 0.04–0.08 Hz
   - *Note:* the code stores the bands fastest-first, so index 1 in the code = B3 in the thesis.
3. **Connectivity:** Pearson correlation between parcels → 100 × 100 matrices per subject, band and component (magnitude / phase); also reduced to 7 × 7 network matrices.
4. **Group comparison:** group-average and binarised (percentage) matrices, CN vs impaired.
5. **Graph theory:** 12 measures with the Brain Connectivity Toolbox (6 global, 6 nodal). Pre-processing: zero diagonal, symmetric, positive weights only, normalised to [0, 1].
6. **Statistics:** group tests with FDR correction, effect sizes, age-adjusted models.
7. **Classification:** four feature sets
   - parcel level: 100 × 100 lower triangle (4,950 features)
   - network level: 7 × 7 incl. diagonal (28 features)
   - global graph measures (6 features)
   - nodal graph measures (6 × 100 = 600 features)

   with scikit-learn classifiers (e.g. MLP) and XGBoost, using standard and nested cross-validation.

![Group-average connectivity, 100 x 100](figures/NG2a_groupaverage_100x100.png)

## Repository structure

```
matlab/
  00_wavelet_demo/            CWT on one subject / ROI (illustration)
  01_cwt_scalograms/          CWT for all subjects and parcels -> scalograms
  02_parcel_level_100x100/    Step1 bands & connectivity -> Step5 (group averages, binarisation, BCT measures)
  03_network_level_7x7/       same chain at network level (7 x 7)
  04_figures/                 brain maps, heatmaps, wavelet summaries
python/
  classification/             classification on all feature sets (standard + nested CV)
  statistics/                 group statistics, numbers reported in the thesis, age check
  figures/                    one script per thesis figure
figures/                      selected figures from the thesis
thesis/                       thesis PDF
```

## Requirements

- **MATLAB R2025b** with the Wavelet Toolbox
- **Python 3.11** (see `requirements.txt`)
- External toolboxes (not included; place them in `external/`):
  - [Brain Connectivity Toolbox](https://sites.google.com/site/bctnet/) → `external/BCT`
  - [BrainSpace](https://github.com/MICA-MNI/BrainSpace) → `external/BrainSpace` (brain surface figures)
  - [GIfTI library for MATLAB](https://github.com/gllmflndn/gifti) → `external/gifti`
- Matrix plotting functions (`plot_matrix.m`, `label.m`, `plot_matrix_7x7.m`, `plot_matrix_ax.m`) are internal tools of the University of Verona lab and are not included. They are only needed for the matrix figures.

## How to run

```bash
pip install -r requirements.txt
```
1. Put the ADNI-derived inputs in `data/`.
2. MATLAB: run `01_cwt_scalograms/Results_100.m`, then the `Step1`–`Step5` scripts in `02_parcel_level_100x100/` (and `03_network_level_7x7/`).
3. Python: run the classification, e.g.
   ```bash
   python python/classification/Classification_3band_multi_features.py --features full --cv nested
   ```
4. Statistics and figures: scripts in `python/statistics/` and `python/figures/`.

## Tools

MATLAB · Python · NumPy · pandas · SciPy · statsmodels · scikit-learn · XGBoost · h5py · Matplotlib · Brain Connectivity Toolbox

## Acknowledgements

Data used in this work were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database. I thank Prof. Ilaria Boscolo Galazzo and Virginia Filippi for their supervision.

## License

Code released under the MIT License (see `LICENSE`). The thesis PDF is © Zohreh Taghibakhshi, all rights reserved.
