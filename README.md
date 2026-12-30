# Quantifying Architectural Influences on Vision Transformer Performance: A Comparative Component-Level Study of DINOv2 and SigLIP for Lung Cancer Histopathological Image Classification

Official codebase for:

> **Quantifying Architectural Influences on Vision Transformer Performance: A Comparative Component-Level Study of DINOv2 and SigLIP for Lung Cancer Histopathological Image Classification**

---

## Overview

This repository provides a unified PyTorch implementation for comparing **DINOv2** (`vit_base_patch14_dinov2`) and **SigLIP** (`google/siglip-base-patch16-224`) across three lung histopathology classes:
- **LUAD** (`adenocarcinoma`): Lung Adenocarcinoma
- **LSCC** (`squamous_cell`): Lung Squamous Cell Carcinoma
- **NM** (`non_malignant`): Non-Malignant Tissue

The codebase covers:
1. **Optuna Hyperparameter Optimization** (`optuna_search.py`): TPE sampler (`seed=42`, 10 trials of 10 epochs) with `MedianPruner(n_startup_trials=5, n_warmup_steps=3)`.
2. **Baseline Training & Evaluation** (`train.py`, `evaluate.py`): Accuracy, Macro-AUC, Macro-F1, Precision, Recall, Specificity, ECE/MCE/Brier (`n_bins=10`), post-hoc Temperature Scaling (strictly positive `T > 0` with convergence check), Confusion Matrices, ROC/PR curves, Confidence Distributions, and Reliability Diagrams.
3. **Controlled Architectural Component Analysis & Depth Sweep** (`run_component_experiments.py`):
   - **A. Patch Size**: `A1` vs `A2` (DINOv2: `vit_base_patch14_dinov2` vs `vit_base_patch16_dinov3`; SigLIP: `siglip-base-patch16-224` vs `siglip-so400m-patch14-224`)
   - **B. Token / Feature Aggregation**: `B1` (Multihead Attention Pooling, MAP) vs `B2` (Mean Pooling)
   - **C. Fine-Tuning Depth**: `C1` (6 blocks) vs `C2` (12 blocks), plus full depth sweep `D0` (frozen), `D3`, `D6`, `D9`, `D12`
   - Includes validation-fitted post-hoc temperature scaling (Before TS / After TS) for every configuration.
4. **CNN & Pathology Foundation Model Baselines** (`train_benchmarks.py`, `models/benchmark_models.py`): ResNet-50, Phikon (`owkin/phikon`), and UNI (`hf-hub:MahmoodLab/UNI`) under the same protocol and classification head.
5. **External Validation on LC25000** (`evaluate_lc25000.py`): Zero-shot evaluation on the 15,000-image LC25000 lung cohort (`lung_aca`, `lung_scc`, `lung_n`).
6. **Computational Cost Benchmarking** (`benchmark_compute.py`): Total/trainable parameters, GFLOPs (at 224×224), peak training/inference GPU memory, and average inference latency (ms/image).
7. **Explainability & Representation Analysis** (`explain.py`, `explainability/gradcam_plus.py`, `utils/embedding_analysis.py`):
   - **Grad-CAM++** (Equations 10–11) at the first LayerNorm of the last transformer block, excluding `[CLS]` for DINOv2.
   - **Attention Rollout** (top 10% attention retained, residual identity added, row-normalized): `[CLS]`-to-patch rollout for DINOv2 (explicit Q·K softmax computed in hook, compatible with fused SDPA) and mean-over-patch-tokens rollout for SigLIP.
   - **Representation metrics**: 768-D Silhouette, Calinski–Harabasz, and Davies–Bouldin scores; t-SNE stability across perplexities `15, 30, 50`; UMAP stability across `(n_neighbors, min_dist) ∈ {(10, 0.05), (15, 0.1), (30, 0.3)}` and seeds `42, 123, 999`; Trustworthiness (`n_neighbors=15`).
8. **Statistical Significance Testing** (`statistical_significance.py`): Paired Bootstrap 95% CIs (2,000 resamples), DeLong's Test (per-class One-vs-Rest ROC-AUC) with **Holm–Bonferroni correction**, and McNemar's Test.

---

## Dataset Split

The 18,000 histopathological image patches (derived from 300 Whole Slide Images from TCIA CPTAC-LUAD and CPTAC-LSCC) are partitioned at the **WSI level (slide level)** (70% / 15% / 15%):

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

### 3. Baseline Training & Evaluation
```bash
python train.py --model dinov2 --data_dir /path/to/dataset --params results/optuna/dinov2/best_params.json
python train.py --model siglip --data_dir /path/to/dataset --params results/optuna/siglip/best_params.json

python evaluate.py --model dinov2 --checkpoint checkpoints/dinov2_baseline_best.pth --data_dir /path/to/dataset --temp_scale
python evaluate.py --model siglip --checkpoint checkpoints/siglip_baseline_best.pth --data_dir /path/to/dataset --temp_scale
```

### 4. Component Analysis & Fine-Tuning Depth Sweep
```bash
python run_component_experiments.py --model dinov2 --data_dir /path/to/dataset --configs A1 A2 B1 B2 C1 C2 D0 D3 D9
python run_component_experiments.py --model siglip --data_dir /path/to/dataset --configs A1 A2 B1 B2 C1 C2 D0 D3 D9
```

### 5. CNN & Pathology Foundation Model Baselines (ResNet-50, Phikon, UNI)
```bash
python train_benchmarks.py --model resnet50 --data_dir /path/to/dataset
python train_benchmarks.py --model phikon --data_dir /path/to/dataset
python train_benchmarks.py --model uni --data_dir /path/to/dataset
```

### 6. External Validation (LC25000)
```bash
python evaluate_lc25000.py --model dinov2 --checkpoint checkpoints/dinov2_baseline_best.pth --lc25000_dir /path/to/LC25000
python evaluate_lc25000.py --model siglip --checkpoint checkpoints/siglip_baseline_best.pth --lc25000_dir /path/to/LC25000
```

### 7. Computational Cost Analysis
```bash
python benchmark_compute.py --models dinov2 siglip --configs A1 A2 B1 B2 C1 C2 --batch_size 32
```

### 8. Explainability & Feature Space Analysis
```bash
python explain.py --model dinov2 --checkpoint checkpoints/dinov2_baseline_best.pth --data_dir /path/to/dataset
python explain.py --model siglip --checkpoint checkpoints/siglip_baseline_best.pth --data_dir /path/to/dataset
```

### 9. Statistical Significance (DINOv2 vs. SigLIP)
```bash
python statistical_significance.py \
    --dinov2_preds results/baseline/dinov2/test_predictions.npz \
    --siglip_preds results/baseline/siglip/test_predictions.npz \
    --out_dir results/statistical_significance
```

---

## Repository Structure

```text
DINOv2_SigLIP_Histopathology/
├── config.py                     # Central configuration & DATASET_SPLIT
├── optuna_search.py              # Optuna TPE hyperparameter optimization
├── train.py                      # Baseline training (DINOv2 / SigLIP)
├── evaluate.py                   # Test evaluation, calibration, & plots
├── run_component_experiments.py  # A/B/C ablations + D0/D3/D6/D9/D12 depth sweep
├── train_benchmarks.py           # ResNet-50, Phikon, UNI baseline training
├── evaluate_lc25000.py           # Zero-shot external validation on LC25000
├── benchmark_compute.py          # Params, GFLOPs, GPU memory, & latency
├── explain.py                    # Grad-CAM++, Attention Rollout, t-SNE, UMAP, Table 6 metrics
├── statistical_significance.py   # Bootstrap 95% CI, DeLong (Holm-Bonferroni), McNemar
├── requirements.txt
├── .gitignore
├── data/
│   ├── __init__.py
│   └── dataset.py                # Dataset, H&E stain augmentation, WeightedRandomSampler
├── models/
│   ├── __init__.py               # Unified baseline & A/B/C variant factory
│   ├── common.py                 # Shared ClassificationHead & MultiheadAttentionPooler
│   ├── dinov2_models.py          # DINOv2 classifier & A1/A2, B1/B2, C1/C2 variants
│   ├── siglip_models.py          # SigLIP classifier & A1/A2, B1/B2, C1/C2 variants
│   └── benchmark_models.py       # ResNet-50, Phikon, and UNI wrappers
├── evaluation/
│   ├── __init__.py
│   └── metrics.py                # Classification, ECE/MCE/Brier, Temperature Scaling, plots
├── explainability/
│   ├── __init__.py
│   └── gradcam_plus.py           # Grad-CAM++ (Eq. 10-11) & Attention Rollout
├── utils/
│   ├── __init__.py
│   ├── trainer.py                # AMP training loop, WarmupCosineScheduler, early stopping
│   └── embedding_analysis.py     # t-SNE/UMAP stability, clustering & trustworthiness metrics
└── scripts/
    └── verify_split.py           # Validate dataset split counts
```

---

## Reproducibility Notes

- **Calibration bins:** `10` bins (`cfg.evaluation.n_calibration_bins`).
- **Temperature scaling:** Fits a strictly positive scalar `T > 0` on validation logits (Guo et al., 2017) and logs convergence status (`temperature_converged`).
- **DINOv2 B1 (MAP) parameter count:** `MultiheadAttentionPooler(embed_dim=768, num_heads=12)` adds `7,087,104` trainable parameters (~7.09M) on top of the baseline DINOv2 encoder + head.
- **Data availability:** Whole-slide images are publicly available from TCIA (CPTAC-LUAD: https://doi.org/10.7937/K9/TCIA.2018.PAT12TBS; CPTAC-LSCC: https://doi.org/10.7937/K9/TCIA.2018.6EMUB5L2).
