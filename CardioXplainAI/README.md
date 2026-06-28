# CardioXplainAI

Complete PyTorch implementation of **CardioXplainAI: Interpretable Hybrid TCN-GRU Deep Learning Framework with Adaptive Attention for ECG-Based Cardiac Abnormality Recognition**.

The package implements the full research pipeline:

1. MIT-BIH ECG download through WFDB.
2. ECG denoising, baseline correction, wavelet filtering, and z-score normalization.
3. R-peak/annotation-centered heartbeat segmentation.
4. AAMI or diagnostic label mapping.
5. Patient-independent training using grouped folds.
6. RhythmTCN-GRUAttNet model with TCN, Bi-GRU, and adaptive attention fusion.
7. Weighted cross-entropy training, ReduceLROnPlateau, and early stopping.
8. Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and fold-wise results.
9. Grad-CAM and adaptive-attention explanation plots.

## Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

### 1. Preprocess MIT-BIH

```bash
python main.py --stage preprocess
```

This downloads MIT-BIH to `data/raw/mitdb` and creates:

```text
data/processed/mitbih_aami_x.npy
data/processed/mitbih_aami_y.npy
data/processed/mitbih_aami_groups.npy
data/processed/mitbih_aami_meta.csv
```

### 2. Train with patient-independent 5-fold CV

```bash
python main.py --stage train --cv 1
```

Outputs are saved under:

```text
outputs/cv_runs/fold_*/checkpoints/best_model.pt
outputs/cv_runs/fold_*/metrics/
outputs/cv_runs/fold_*/figures/
outputs/cv_runs/cv_summary.csv
outputs/cv_runs/cv_mean_std.csv
```

### 3. Single-run training

```bash
python main.py --stage train --cv 0
```

### 4. Evaluate a checkpoint

```bash
python main.py --stage evaluate --checkpoint outputs/cv_runs/fold_1/checkpoints/best_model.pt
```

### 5. Generate Grad-CAM and attention explanations

```bash
python main.py --stage explain --checkpoint outputs/cv_runs/fold_1/checkpoints/best_model.pt --sample_id 10
```

Explanation figures will be saved in:

```text
outputs/explanations/
```

## Label Modes

Set `dataset.label_mode` in `config.yaml`.

### AAMI mode

```text
N, S, V, F, Q
```

### Diagnostic mode

```text
Normal, LBBB, RBBB, PVC, Others
```

## Important Notes

- Default split is record/patient-aware through `StratifiedGroupKFold`.
- MIT-BIH record ID is used as the patient group to avoid leakage.
- The default segment length is 180 samples, matching the experimental setup.
- The code is intended to be reproducible and publication-ready, but final performance depends on hardware, PyTorch/CUDA versions, and exact dataset availability.

## Colab Recommendation

For Google Colab, upload the project folder, then run:

```bash
!pip install -r requirements.txt
!python main.py --stage preprocess
!python main.py --stage train --cv 1
```

For a quick smoke test, set these values in `config.yaml`:

```yaml
dataset:
  max_records: 3
training:
  epochs: 2
  folds: 2
```

Then run preprocessing and training.
