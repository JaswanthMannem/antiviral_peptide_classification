# Antiviral Peptide (AVP) Identification: Reproducibility Study & Biophysical Ensemble Optimization

A modular, end-to-end machine learning pipeline reproducing and extending **"A Comparative Study of Machine Learning Models for Identification of Antiviral Peptides Using Various Encoded Features"** (*IEEE/ACM Transactions on Computational Biology and Bioinformatics*, 2026) by A. S. M. Shakil Ahamed et al.

This repository provides a reproducible Python workflow (managed via `uv`) and an interactive Streamlit dashboard (`app.py`) that benchmarks 11 classifiers across four sequence representations (`AAC`, `PAAC`, `QSO`, `Merged`), audits dataset hygiene and cross-split sequence homology leakage, and introduces a regularized boosting ensemble with biophysical feature engineering and SHAP pruning—lifting independent test Matthews Correlation Coefficient (MCC) from **0.8435** to **0.9391** ($p = 7.29 \times 10^{-10}$).

---

## Table of Contents
1. [Reference Study & Core Objectives](#1-reference-study--core-objectives)
2. [Key Reproducibility & Scientific Findings](#2-key-reproducibility--scientific-findings)
3. [Repository Architecture](#3-repository-architecture)
4. [Benchmark & Optimization Results](#4-benchmark--optimization-results)
5. [Setup, Execution & Dashboard Guide](#5-setup-execution--dashboard-guide)
6. [Citation](#6-citation)

---

## 1. Reference Study & Core Objectives

Antiviral Peptides (AVPs) are short host-defense sequences capable of inhibiting viral attachment, membrane fusion, and replication with high specificity. Because wet-lab synthesis and plaque assays are costly across large peptide libraries, machine learning classifiers offer rapid *in silico* screening.

* **Reference Paper:** A. S. M. Shakil Ahamed et al., [*"A Comparative Study of Machine Learning Models for Identification of Antiviral Peptides Using Various Encoded Features"*](paper_repo/A_Comparative_Study_of_Machine_Learning_Models_for_Identification_of_Antiviral_Peptides_Using_Various_Encoded_Features.pdf), IEEE/ACM Transactions on Computational Biology and Bioinformatics (TCBB), 2026.
* **Project Goals:**
  1. **Faithful Baseline Reproduction:** Re-implement the paper's exact preprocessing, Stratified 10-Fold Cross-Validation, in-fold SMOTE oversampling, and Table II hyperparameters across 11 classifiers (`RF`, `LR`, `XGB`, `KNN`, `Bagging`, `MLP`, `SVC`, `ET`, `LGBM`, `GB`, `GNB`) on `AAC` (20D), `PAAC` (22D), `QSO` (44D), and `Merged` (86D) encodings.
  2. **Data Hygiene & Leakage Audit:** Verify label integrity, sequence deduplication, and generalization under a strict non-homologous test filter.
  3. **Domain-Driven Optimization:** Augment sequence-order encodings with 15 physicochemical descriptors, prune noisy dimensions via SHAP, tune regularized tree hyperparameters via Optuna, and build a heterogeneous soft-voting ensemble (`LightGBM + CatBoost + XGBoost`).
  4. **Interactive Result Exploration:** Provide a local Streamlit dashboard (`app.py`) for inspecting model comparisons, cross-validation trajectories, SHAP feature attributions, and live peptide biophysical profiles.

---

## 2. Key Reproducibility & Scientific Findings

1. **Missing Target Values in Published CSVs:** In `paactrainpos.csv` and `qostrainpos.csv`, all `8,724` negative-class rows contain `NaN` in the `Target` column, whereas `aactrainpos.csv` explicitly encodes them as `0`. Aligning labels against `aactrainpos.csv` recovers the full `17,898`-sample training distribution (`9,174` AVP / `8,724` Non-AVP).
2. **FASTA Deduplication Alignment:** Raw `.fasta` files contain `20,096` training sequences and `8,612` test sequences; preserving first-occurrence unique sequences (`dict.fromkeys`) yields exact 1-to-1 row alignment with the `17,898` training and `7,909` test rows in the `iLearnPlus` CSV matrices.
3. **Individual Split vs. Merged Split Leakage:** Individual encodings (`AAC`: 91.47%, `PAAC`: 91.76%, `QSO`: 90.48%) match Tables III–V on the untouched `7,909`-peptide test set, where LightGBM achieves **92.14% Accuracy / 0.8435 MCC** on `Merged` (86D) while running **~30× faster** than standard Gradient Boosting (`17.29s` vs. `513.08s`). The paper's 98% accuracy in Table VI stems from pooling train and test into `Datasets (Merged)` (`26,972` / `6,744`) and re-splitting 80/20, introducing cross-split homology overlap.
4. **Biophysical Augmentation + Regularization:** Adding 15 `Biopython` descriptors (net charge at pH 7.4, charge density, isoelectric point $pI$, GRAVY hydrophobicity, aromaticity, instability index, secondary structure fractions, cationic/hydrophobic ratios, molecular weight, and length), pruning `101D -> 75D` via SHAP, and tuning regularized shallow trees (`max_depth=5, num_leaves=21`) cuts LightGBM runtime by 34% (`17.29s -> 11.43s`) while boosting test MCC by **+0.0951**.

---

## 3. Repository Architecture

```text
antiviral_peptide_classification/
├── app.py                          # Interactive Streamlit dashboard for metrics, SHAP & sequence profiling
├── data/
│   ├── raw/                        # Original 10 FASTA and iLearnPlus CSV files (AAC, PAAC, QSO)
│   └── processed/                  # Generated 101D augmented Parquet matrices & label arrays
├── paper_repo/                     # Reference paper PDF & upstream materials (excluded from Git)
├── results/
│   ├── baseline/                   # Baseline metrics, 10-fold CV scores, ROC curves & confusion matrices
│   ├── optimized/                  # Homology audit, SHAP rankings, Optuna params & ensemble results
│   └── presentation/               # 300-DPI publication figures for slides and reports
├── src/
│   ├── config.py                   # Centralized path and file registry loaded from pyproject.toml
│   ├── reproduce_baseline.py       # 11-model x 4-encoding baseline benchmark (10-fold CV + test)
│   ├── features.py                 # FASTA deduplication & 15 Biopython biophysical feature extraction
│   ├── homology_split.py           # Strict 3-mer Jaccard non-homologous test filter & leakage audit
│   ├── optimize_model.py           # SHAP pruning (75D), Optuna tuning & LGBM+CatBoost+XGB ensemble
│   └── evaluate_stats.py           # Generates high-DPI comparative & progression charts
├── pyproject.toml                  # Project dependencies and [tool.avp] path configuration
├── uv.lock                         # Locked reproducible dependency environment
└── README.md
```

---

## 4. Benchmark & Optimization Results

### A. Reproduced Baseline Across Feature Encodings (`N = 7,909` Independent Test Set)

| Classifier | AAC Acc / MCC | PAAC Acc / MCC | QSO Acc / MCC | Merged (86D) Acc / MCC | Merged Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Best)** | 0.9147 / 0.8298 | 0.9176 / 0.8354 | 0.9048 / 0.8099 | **0.9214 / 0.8435** | **17.29s** |
| **Gradient Boosting** | 0.9183 / 0.8374 | 0.9150 / 0.8308 | 0.9047 / 0.8096 | 0.9179 / 0.8370 | 513.08s |
| **XGBoost** | 0.9188 / 0.8385 | 0.9148 / 0.8304 | 0.9067 / 0.8137 | 0.9167 / 0.8342 | 9.32s |
| **Random Forest** | 0.9047 / 0.8112 | 0.9059 / 0.8140 | 0.8994 / 0.8000 | 0.9101 / 0.8219 | 10.82s |
| **Extra Trees** | 0.9033 / 0.8072 | 0.8986 / 0.7976 | 0.9058 / 0.8139 | 0.9101 / 0.8219 | 6.46s |
| **MLP** | 0.8517 / 0.7034 | 0.8445 / 0.6888 | 0.9071 / 0.8149 | 0.8972 / 0.7943 | 35.99s |
| **SVC (RBF)** | 0.8570 / 0.7138 | 0.8561 / 0.7121 | 0.9007 / 0.8026 | 0.8672 / 0.7344 | 193.57s |
| **Bagging** | 0.8763 / 0.7528 | 0.8722 / 0.7445 | 0.8683 / 0.7368 | 0.8847 / 0.7692 | 6.24s |
| **KNN** | 0.8111 / 0.6363 | 0.8112 / 0.6366 | 0.8622 / 0.7242 | 0.8127 / 0.6390 | 1.58s |
| **Logistic Regression** | 0.6953 / 0.3902 | 0.6952 / 0.3900 | 0.7605 / 0.5208 | 0.7690 / 0.5378 | 1.20s |
| **Gaussian NB** | 0.7284 / 0.4611 | 0.7231 / 0.4515 | 0.5819 / 0.2695 | 0.6964 / 0.4366 | 1.00s |

---

### B. Baseline vs. Optimized Pipeline & Strict Non-Homologous Audit

| Model Pipeline | Features | Test Split | 10-Fold CV Acc | Test Acc | F1 Score | ROC-AUC | PR-AUC | MCC |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paper Baseline LGBM** | 86D | Original (`N=7,909`) | 0.9163 | 0.9214 | 0.9249 | 0.9745 | — | 0.8435 |
| **Paper Baseline LGBM** | 86D | Strict Non-Homologous (`N=5,485`) | — | 0.9189 | 0.9183 | 0.9731 | — | 0.8396 |
| **Optuna Reg-LGBM (Ours)** | **75D** | Original (`N=7,909`) | 0.9659 | **0.9690** | **0.9703** | **0.9945** | 0.9933 | **0.9386** |
| **Optuna Reg-LGBM (Ours)** | **75D** | Strict Non-Homologous (`N=5,485`) | 0.9659 | 0.9648 | 0.9642 | 0.9932 | 0.9902 | 0.9305 |
| **Hybrid Ensemble (Ours)** | **75D** | Original (`N=7,909`) | **0.9667** | **0.9691** | **0.9705** | **0.9947** | **0.9936** | **0.9391** |
| **Hybrid Ensemble (Ours)** | **75D** | Strict Non-Homologous (`N=5,485`) | **0.9667** | **0.9648** | **0.9643** | **0.9937** | **0.9909** | **0.9309** |

* **Statistical Significance (10-Fold CV Paired $t$-Test vs. Paper Baseline LGBM):**
  * `Optuna_Reg_LGBM`: $t = 25.4781, \; p = 1.0639 \times 10^{-9}$
  * `Hybrid_Boosting_Ensemble`: $t = 26.5843, \; p = 7.2907 \times 10^{-10}$

---

## 5. Setup, Execution & Dashboard Guide

### Prerequisites
* Python `3.11+` and [`uv`](https://docs.astral.sh/uv/)
* **macOS users (Apple Silicon / Intel):** Install OpenMP runtime for LightGBM/XGBoost:
  ```bash
  brew install libomp
  ```

### Installation & Reproducing All Results
```bash
# 1. Sync environment from pyproject.toml and uv.lock
uv sync

# 2. Reproduce all 11 baseline classifiers across AAC, PAAC, QSO, and Merged
uv run python -m src.reproduce_baseline

# 3. Extract 15 biophysical descriptors and run the strict non-homologous leakage audit
uv run python -m src.homology_split

# 4. Run SHAP pruning (101D -> 75D), Optuna tuning, soft-voting ensemble, and paired t-tests
uv run python -m src.optimize_model

# 5. Regenerate all 300-DPI presentation charts in results/presentation/
uv run python -m src.evaluate_stats

# 6. Launch the interactive Streamlit results dashboard
uv run streamlit run app.py
```

---

## 6. Citation

If you use this codebase or reference the underlying dataset and baseline benchmark, please cite the original study:

```bibtex
@article{ahamed2026comparative,
  title={A Comparative Study of Machine Learning Models for Identification of Antiviral Peptides Using Various Encoded Features},
  author={Ahamed, A. S. M. Shakil and others},
  journal={IEEE/ACM Transactions on Computational Biology and Bioinformatics},
  year={2026},
  publisher={IEEE}
}
```