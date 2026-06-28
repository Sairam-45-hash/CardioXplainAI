from pathlib import Path
from typing import List, Optional
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize


def _ensure(path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def plot_loss_curves(history, out_path: str, dpi: int = 600):
    _ensure(out_path)
    plt.figure(figsize=(7, 5))
    plt.plot(history.get("train_loss", []), label="Train Loss")
    plt.plot(history.get("val_loss", []), label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def plot_confusion_matrix_fig(y_true, y_pred, class_names: List[str], out_path: str, normalize: bool = True, dpi: int = 600):
    _ensure(out_path)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    data = cm.astype(float)
    if normalize:
        denom = data.sum(axis=1, keepdims=True)
        data = np.divide(data, denom, out=np.zeros_like(data), where=denom != 0)
    plt.figure(figsize=(7, 6))
    plt.imshow(data, aspect="auto")
    plt.title("Confusion Matrix" + (" (Normalized)" if normalize else ""))
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.xticks(np.arange(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(np.arange(len(class_names)), class_names)
    plt.colorbar()
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            text = f"{data[i, j]:.2f}" if normalize else str(cm[i, j])
            plt.text(j, i, text, ha="center", va="center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def plot_roc_curves(y_true, y_prob, class_names: List[str], out_path: str, dpi: int = 600):
    _ensure(out_path)
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=np.arange(n_classes))
    plt.figure(figsize=(7, 6))
    for i, name in enumerate(class_names):
        if y_bin[:, i].sum() == 0 or y_bin[:, i].sum() == len(y_bin):
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("One-vs-Rest ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def plot_ecg_with_heatmap(segment, heatmap, title: str, out_path: str, dpi: int = 600):
    _ensure(out_path)
    segment = np.asarray(segment).reshape(-1)
    heatmap = np.asarray(heatmap).reshape(-1)
    if len(heatmap) != len(segment):
        heatmap = np.interp(np.linspace(0, 1, len(segment)), np.linspace(0, 1, len(heatmap)), heatmap)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    x = np.arange(len(segment))
    plt.figure(figsize=(9, 4))
    plt.plot(x, segment, linewidth=1.2, label="ECG Segment")
    plt.scatter(x, segment, c=heatmap, s=12, label="Saliency")
    plt.title(title)
    plt.xlabel("Sample Index")
    plt.ylabel("Normalized Amplitude")
    plt.colorbar(label="Grad-CAM Intensity")
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def plot_attention_summary(alpha, out_path: str, dpi: int = 600):
    _ensure(out_path)
    a = float(np.asarray(alpha).mean())
    plt.figure(figsize=(5, 4))
    plt.bar(["TCN Morphology", "Bi-GRU Rhythm"], [a, 1.0 - a])
    plt.ylim(0, 1)
    plt.ylabel("Mean Contribution")
    plt.title("Adaptive Attention Fusion Contribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def plot_fold_metrics(fold_df, out_path: str, dpi: int = 600):
    _ensure(out_path)
    metrics = [m for m in ["accuracy", "macro_f1", "weighted_f1", "macro_auc"] if m in fold_df.columns]
    plt.figure(figsize=(8, 5))
    x = np.arange(len(fold_df))
    for m in metrics:
        plt.plot(x, fold_df[m], marker="o", label=m)
    plt.xlabel("Fold")
    plt.ylabel("Score")
    plt.title("Fold-wise Performance")
    plt.xticks(x, [str(i) for i in fold_df.get("fold", x)])
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi)
    plt.close()
