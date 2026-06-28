# CardioXplainAI

**CardioXplainAI** is an interpretable deep learning framework for ECG-based cardiac abnormality recognition. It combines a **Temporal Convolutional Network (TCN)** and **Bidirectional Gated Recurrent Unit (Bi-GRU)** with **Adaptive Attention Fusion** and explainability using **Grad-CAM** and **Attention-based Saliency Visualization**.

The framework is designed for automated ECG heartbeat classification using benchmark ECG datasets such as the **MIT-BIH Arrhythmia Database**. It supports patient-independent evaluation, class imbalance handling, explainable AI (XAI), and publication-ready result generation.
# CardioXplainAI

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20993196.svg)](https://doi.org/10.5281/zenodo.20993196)

**CardioXplainAI** is an interpretable deep learning framework for ECG-based cardiac abnormality recognition...

---

# Project Title

**Interpretable Hybrid TCN-GRU Deep Learning Framework with Adaptive Attention for ECG-Based Cardiac Abnormality Recognition**

---

# Core Framework

- **Framework:** CardioXplainAI
- **Deep Learning Model:** RhythmTCN-GRUAttNet

---

# Key Features

- ECG Signal Preprocessing
- WFDB-based MIT-BIH Dataset Loading
- ECG Filtering & Normalization
- R-Peak Detection
- Heartbeat Segmentation
- AAMI ECG Beat Label Mapping
- Hybrid TCN + Bi-GRU Architecture
- Adaptive Attention Feature Fusion
- Weighted Cross-Entropy Loss
- Patient-Independent Cross Validation
- Accuracy, Precision, Recall, F1-score & ROC-AUC Evaluation
- Confusion Matrix Generation
- ROC Curve Plotting
- Grad-CAM Explainability
- Attention Contribution Visualization
- Modular PyTorch Implementation

---

# Architecture Overview

```text
Raw ECG Signal
      │
      ▼
Signal Preprocessing
      │
      ▼
R-Peak Detection
      │
      ▼
Heartbeat Segmentation
      │
      ▼
Label Mapping
      │
      ▼
RhythmTCN-GRUAttNet
      │
 ┌────┴─────┐
 ▼          ▼
TCN       Bi-GRU
Branch    Branch
 │          │
 └────┬─────┘
      ▼
Adaptive Attention Fusion
      ▼
Dense Layer
      ▼
Softmax Classifier
      ▼
Evaluation + Explainability
```

---

# Repository Structure

```text
CardioXplainAI/
│
├── README.md
├── requirements.txt
├── config.yaml
├── main.py
│
├── src/
│   ├── data_download.py
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── label_mapping.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── explainability.py
│   ├── visualization.py
│   └── utils.py
│
├── experiments/
│   ├── train_mitbih.py
│   ├── cross_validate.py
│   ├── external_test_ptb.py
│   ├── external_test_incart.py
│   └── ablation_ecg5000.py
│
├── notebooks/
│   └── CardioXplainAI_Colab_Demo.ipynb
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
│
└── outputs/
    ├── checkpoints/
    ├── logs/
    ├── metrics/
    ├── figures/
    └── explanations/
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/your-username/CardioXplainAI.git

cd CardioXplainAI
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Requirements

```text
Python >= 3.8

torch
numpy
pandas
scipy
scikit-learn
matplotlib
seaborn
wfdb
pywavelets
pyyaml
tqdm
```

For GPU acceleration, install the CUDA-enabled version of PyTorch.

---

# Dataset

## Primary Dataset

| Property | Value |
|----------|-------|
| Dataset | MIT-BIH Arrhythmia Database |
| Source | PhysioNet |
| Sampling Rate | 360 Hz |
| Annotation | Beat-Level ECG |

The dataset is downloaded automatically using the **WFDB** package.

## External Validation Datasets

- PTB Diagnostic ECG Database
- INCART 12-Lead Arrhythmia Database
- ECG5000 Dataset

---

# ECG Label Mapping

| Class | MIT-BIH Labels | Description |
|--------|----------------|-------------|
| N | N, L, R, e, j | Normal & Non-Ectopic |
| S | A, a, J, S | Supraventricular Beats |
| V | V, E | Ventricular Beats |
| F | F | Fusion Beats |
| Q | /, f, Q | Unknown / Paced / Noisy |

---

# Configuration

```yaml
dataset:
  name: MITBIH
  sampling_rate: 360
  segment_length: 180
  label_mode: aami
  channel: MLII

training:
  batch_size: 64
  epochs: 100
  learning_rate: 0.001
  optimizer: adam
  scheduler: reduce_on_plateau
  scheduler_factor: 0.1
  scheduler_patience: 10
  early_stopping_patience: 15
  folds: 5
  seed: 42

model:
  tcn_filters: [64,64,128,128]
  kernel_size: 3
  dilations: [1,2,4,8]
  gru_hidden: 128
  gru_layers: 2
  dense_units: 128
  dropout: 0.3
  fusion: adaptive_attention

outputs:
  save_dir: outputs
  dpi: 600
```

---

# Running the Framework

## Step 1: Download and Prepare Dataset

```bash
python main.py --stage preprocess --dataset mitbih
```

---

## Step 2: Train the Model

```bash
python main.py --stage train --dataset mitbih
```

---

## Step 3: Run 5-Fold Cross Validation

```bash
python main.py --stage cross_validate --dataset mitbih
```

---

## Step 4: Evaluate Model

```bash
python main.py --stage evaluate \
--checkpoint outputs/checkpoints/best_model.pt
```

---

## Step 5: Generate Explainability

```bash
python main.py --stage explain \
--checkpoint outputs/checkpoints/best_model.pt \
--sample_id 10
```

---

# Model Architecture

| Component | Configuration |
|------------|---------------|
| Input | ECG Segment |
| TCN Block 1 | 64 Filters, Kernel=3, Dilation=1 |
| TCN Block 2 | 64 Filters, Kernel=3, Dilation=2 |
| TCN Block 3 | 128 Filters, Kernel=3, Dilation=4 |
| TCN Block 4 | 128 Filters, Kernel=3, Dilation=8 |
| Bi-GRU | 2 Layers, Hidden Size=128 |
| Fusion | Adaptive Attention |
| Dense Layer | 128 Neurons + ReLU + Dropout |
| Output | Softmax |

---

# Training Strategy

- Weighted Cross-Entropy Loss
- Adam Optimizer
- ReduceLROnPlateau Scheduler
- Early Stopping
- Dropout Regularization
- Patient-Independent Grouped Cross Validation
- Record-Level Splitting
- Fixed Random Seed
- Deterministic Training

This prevents patient-level data leakage while improving model generalization.

---

# Evaluation Metrics

The framework reports

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- ROC-AUC
- Per-Class Precision
- Per-Class Recall
- Per-Class F1-score
- Confusion Matrix
- ROC Curves
- Fold-wise Mean ± Standard Deviation

---

# Explainability

## Grad-CAM

Grad-CAM highlights ECG regions contributing most to the predicted cardiac abnormality using the final TCN feature maps.

## Adaptive Attention

The adaptive attention module estimates the importance of each branch.

Interpretation:

- Higher TCN Attention → Local waveform morphology dominates.
- Higher Bi-GRU Attention → Temporal rhythm dependency dominates.

---

# Output Directory

```text
outputs/
│
├── checkpoints/
│   └── best_model.pt
│
├── metrics/
│   ├── classification_report.csv
│   ├── fold_metrics.csv
│   └── average_metrics.csv
│
├── figures/
│   ├── confusion_matrix.png
│   ├── roc_curves.png
│   ├── training_loss.png
│   └── foldwise_performance.png
│
└── explanations/
    ├── gradcam_sample.png
    └── attention_sample.png
```

---

# Google Colab

Use **GPU Runtime**:

```text
Runtime
   ↓
Change Runtime Type
   ↓
GPU
```

Execution Order:

1. Install Dependencies
2. Download MIT-BIH Dataset
3. Preprocess ECG
4. Train RhythmTCN-GRUAttNet
5. Evaluate Performance
6. Generate Explainability

---

# Expected Outputs

- Classification Reports
- Fold-wise Performance Tables
- ROC-AUC Curves
- Confusion Matrix
- Training & Validation Curves
- Grad-CAM ECG Heatmaps
- Attention Visualization
- Cross-Dataset Validation Results
- Publication-Ready Tables & Figures

---

# Reproducibility

Random seeds are fixed for:

- Python
- NumPy
- PyTorch
- CUDA

Deterministic training is enabled whenever supported.

---
# License

**MIT License**

Released for academic and research purposes.

---

# Disclaimer

This framework is intended for research and educational use only. It is **not** a certified medical device and should not be used for clinical diagnosis without appropriate medical validation, regulatory approval, and expert supervision.

---

# Contact

For issues, feature requests, or collaborations, please open a GitHub Issue or contact the project maintainer.

---

**CardioXplainAI**  
**Explainable Deep Learning Framework for Intelligent ECG-Based Cardiac Abnormality Recognition**
---
