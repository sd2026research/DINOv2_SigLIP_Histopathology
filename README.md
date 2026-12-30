# Quantifying Architectural Influences on Vision Transformer Performance: A Comparative Component-Level Study of DINOv2 and SigLIP for Lung Cancer Histopathological Image Classification

Source code for comparing **DINOv2** (`vit_base_patch14_dinov2`) and **SigLIP** (`google/siglip-base-patch16-224`) on three lung histopathology classes (`adenocarcinoma`, `squamous_cell`, `non_malignant`).

## Dataset Split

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

```text
dataset/
├── train/  (adenocarcinoma, squamous_cell, non_malignant)
├── val/    (adenocarcinoma, squamous_cell, non_malignant)
└── test/   (adenocarcinoma, squamous_cell, non_malignant)
```

## Installation

```bash
python -m venv venv
venv\Scripts\activate   # Windows (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

## Usage

```bash
# Verify dataset split
python scripts/verify_split.py --data_dir /path/to/dataset --strict

# Hyperparameter search
python optuna_search.py --model dinov2 --data_dir /path/to/dataset --n_trials 10 --trial_epochs 10
python optuna_search.py --model siglip --data_dir /path/to/dataset --n_trials 10 --trial_epochs 10

# Baseline training & evaluation
python train.py --model dinov2 --data_dir /path/to/dataset --params results/optuna/dinov2/best_params.json
python train.py --model siglip --data_dir /path/to/dataset --params results/optuna/siglip/best_params.json
python evaluate.py --model dinov2 --checkpoint checkpoints/dinov2_baseline_best.pth --data_dir /path/to/dataset --temp_scale
python evaluate.py --model siglip --checkpoint checkpoints/siglip_baseline_best.pth --data_dir /path/to/dataset --temp_scale

# Component experiments (A, B, C) & depth sweep (D0, D3, D9)
python run_component_experiments.py --model dinov2 --data_dir /path/to/dataset --configs A1 A2 B1 B2 C1 C2 D0 D3 D9
python run_component_experiments.py --model siglip --data_dir /path/to/dataset --configs A1 A2 B1 B2 C1 C2 D0 D3 D9

# Additional baselines (ResNet-50, Phikon, UNI)
python train_benchmarks.py --model resnet50 --data_dir /path/to/dataset
python train_benchmarks.py --model phikon --data_dir /path/to/dataset
python train_benchmarks.py --model uni --data_dir /path/to/dataset

# External validation (LC25000)
python evaluate_lc25000.py --model dinov2 --checkpoint checkpoints/dinov2_baseline_best.pth --lc25000_dir /path/to/LC25000
python evaluate_lc25000.py --model siglip --checkpoint checkpoints/siglip_baseline_best.pth --lc25000_dir /path/to/LC25000

# Compute benchmark
python benchmark_compute.py --models dinov2 siglip --configs A1 A2 B1 B2 C1 C2 --batch_size 32

# Explainability & embedding analysis
python explain.py --model dinov2 --checkpoint checkpoints/dinov2_baseline_best.pth --data_dir /path/to/dataset
python explain.py --model siglip --checkpoint checkpoints/siglip_baseline_best.pth --data_dir /path/to/dataset

# Statistical significance
python statistical_significance.py \
    --dinov2_preds results/baseline/dinov2/test_predictions.npz \
    --siglip_preds results/baseline/siglip/test_predictions.npz \
    --out_dir results/statistical_significance
```

## Structure

```text
DINOv2_SigLIP_Histopathology/
├── config.py
├── optuna_search.py
├── train.py
├── evaluate.py
├── run_component_experiments.py
├── train_benchmarks.py
├── evaluate_lc25000.py
├── benchmark_compute.py
├── explain.py
├── statistical_significance.py
├── requirements.txt
├── data/dataset.py
├── models/ (common.py, dinov2_models.py, siglip_models.py, benchmark_models.py)
├── evaluation/metrics.py
├── explainability/gradcam_plus.py
├── utils/ (trainer.py, embedding_analysis.py)
└── scripts/verify_split.py
```

## Data Availability

Whole-slide images are publicly available from The Cancer Imaging Archive (CPTAC-LUAD: https://doi.org/10.7937/K9/TCIA.2018.PAT12TBS; CPTAC-LSCC: https://doi.org/10.7937/K9/TCIA.2018.6EMUB5L2).
