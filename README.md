# Component-Level Comparison of DINOv2 and SigLIP for Lung Cancer Histopathology

Official codebase for:

> **Determining the Architectural Basis of Performance Differences in Vision Transformer Models: A Comparative Component-Level Study of DINOv2 and SigLIP for Lung Cancer Histopathological Image Classification**

---

## Overview

This repository provides a clean, unified, and reproducible PyTorch implementation for comparing **DINOv2** (`vit_base_patch14_dinov2`) and **SigLIP** (`google/siglip-base-patch16-224`) across three lung histopathology classes:
- **LUAD** (`adenocarcinoma`): Lung Adenocarcinoma
- **LSCC** (`squamous_cell`): Lung Squamous Cell Carcinoma
- **NM** (`non_malignant`): Non-Malignant Tissue

Beyond baseline comparison, the codebase implements:
1. **Optuna Hyperparameter Optimization** (`optuna_search.py`) with a shared TPE search space.
2. **Controlled Architectural Component Analysis** (`run_component_experiments.py`) evaluating three factors (`A`, `B`, `C`) one at a time:
   - **A. Patch Size**: `A1` vs `A2` (DINOv2: 14×14 vs 16×16; SigLIP: 16×16 vs 14×14)
   - **B. Token / Feature Aggregation**: `B1` (MAP) vs `B2` (Mean Pooling)
   - **C. Fine-Tuning Depth**: `C1` (6 transformer blocks) vs `C2` (12 transformer blocks)
3. **Classification & Calibration Evaluation** (`evaluate.py`): Accuracy, Macro-AUC, Macro-F1, Precision, Recall, Specificity, ECE, MCE, Brier Score, Temperature Scaling, Confusion Matrices, ROC/PR curves, Confidence Distributions, and Reliability Diagrams.
4. **Explainability & Representation Analysis** (`explain.py`): Grad-CAM++, Attention Rollout, t-SNE, and UMAP.
5. **Statistical Significance Testing** (`statistical_significance.py`): Paired Bootstrap 95% CIs (2,000 resamples), DeLong's Test (per-class One-vs-Rest ROC-AUC), and McNemar's Test.

---

## Dataset Split

The 18,000 histopathological image patches (derived from 300 Whole Slide Images from TCIA CPTAC-LUAD and CPTAC-LSCC) are partitioned at the WSI level (70% / 15% / 15%):

| Dataset characteristics | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| WSI-level distribution | 70% | 15% | 15% | — |
| CPTAC-LUAD WSIs | 105 | 23 | 22 | 150 |
| CPTAC-LSCC WSIs | 105 | 22 | 23 | 150 |
| **Total WSIs** | **210** | **45** | **45** | **300** |
| Annotated LUAD WSIs | 51 | 11 | 11 | 73 |
| Annotated LSCC WSIs | 56 | 12 | 12 | 80 |
| **Total annotated WSIs** | **107** | **23** | **23** | **153** |
| Histopathological patch distribution | 64.2% | 13.8% | 22.1% | — |
| LUAD patches | 4,814 | 1,032 | 2,110 | 7,956 |
| NM patches | 2,246 | 481 | 740 | 3,467 |
| LSCC patches | 4,493 | 963 | 1,121 | 6,577 |
| **Total extracted patches** | **11,553** | **2,476** | **3,971** | **18,000** |

Expected directory structure:
```text
dataset/
├── train/
│   ├── adenocarcinoma/
│   ├── squamous_cell/
│   └── non_malignant/
├── val/
│   ├── adenocarcinoma/
│   ├── squamous_cell/
│   └── non_malignant/
└── test/
    ├── adenocarcinoma/
    ├── squamous_cell/
    └── non_malignant/
```

---

## Installation

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

### 1. Verify Dataset Split
```bash
python scripts/verify_split.py --data_dir /path/to/dataset --strict
```

### 2. Hyperparameter Optimization (Optuna)
```bash
python optuna_search.py --model dinov2 --data_dir /path/to/dataset --n_trials 10 --trial_epochs 10
python optuna_search.py --model siglip --data_dir /path/to/dataset --n_trials 10 --trial_epochs 10
```

### 3. Baseline Training
```bash
python train.py --model dinov2 --data_dir /path/to/dataset --params results/optuna/dinov2/best_params.json
python train.py --model siglip --data_dir /path/to/dataset --params results/optuna/siglip/best_params.json
```

### 4. Baseline Evaluation & Calibration
```bash
python evaluate.py --model dinov2 --checkpoint checkpoints/dinov2_baseline_best.pth --data_dir /path/to/dataset --temp_scale
python evaluate.py --model siglip --checkpoint checkpoints/siglip_baseline_best.pth --data_dir /path/to/dataset --temp_scale
```

### 5. Controlled Architectural Component Analysis (A, B, C)
```bash
python run_component_experiments.py --model dinov2 --data_dir /path/to/dataset --configs A1 A2 B1 B2 C1 C2
python run_component_experiments.py --model siglip --data_dir /path/to/dataset --configs A1 A2 B1 B2 C1 C2
```

### 6. Explainability & Feature Space Visualization
```bash
python explain.py --model dinov2 --checkpoint checkpoints/dinov2_baseline_best.pth --data_dir /path/to/dataset
python explain.py --model siglip --checkpoint checkpoints/siglip_baseline_best.pth --data_dir /path/to/dataset
```

### 7. Statistical Significance (DINOv2 vs. SigLIP)
```bash
python statistical_significance.py \
    --dinov2_preds results/baseline/dinov2/test_predictions.npz \
    --siglip_preds results/baseline/siglip/test_predictions.npz \
    --out_dir results/statistical_significance
```

---

## Repository Structure

```text
dinov2-siglip-histopathology/
├── config.py                     # Central configuration & DATASET_SPLIT
├── optuna_search.py              # Optuna TPE hyperparameter optimization
├── train.py                      # Baseline training (DINOv2 / SigLIP)
├── evaluate.py                   # Test evaluation, calibration, & plots
├── run_component_experiments.py  # Controlled A/B/C architectural ablations
├── explain.py                    # Grad-CAM++, Attention Rollout, t-SNE, UMAP
├── statistical_significance.py   # Bootstrap 95% CI, DeLong's & McNemar's tests
├── requirements.txt
├── .gitignore
├── data/
│   ├── __init__.py
│   └── dataset.py                # Dataset, H&E stain augmentation, WeightedRandomSampler
├── models/
│   ├── __init__.py               # Unified baseline & A/B/C variant factory
│   ├── common.py                 # Shared ClassificationHead & MultiheadAttentionPooler
│   ├── dinov2_models.py          # DINOv2 classifier & A1/A2, B1/B2, C1/C2 variants
│   └── siglip_models.py          # SigLIP classifier & A1/A2, B1/B2, C1/C2 variants
├── evaluation/
│   ├── __init__.py
│   └── metrics.py                # Classification, ECE/MCE/Brier, Temperature Scaling, plots
├── explainability/
│   ├── __init__.py
│   └── gradcam_plus.py           # Grad-CAM++ & Attention Rollout (DINOv2 & SigLIP)
├── utils/
│   ├── __init__.py
│   ├── trainer.py                # AMP training loop, WarmupCosineScheduler, early stopping
│   └── embedding_analysis.py     # t-SNE & UMAP embedding extraction & visualization
└── scripts/
    └── verify_split.py           # Validate dataset split counts
```

