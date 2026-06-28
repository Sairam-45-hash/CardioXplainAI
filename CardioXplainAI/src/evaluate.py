from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, roc_auc_score
from torch.utils.data import DataLoader

from .dataset import ECGDataset
from .visualization import plot_confusion_matrix_fig, plot_roc_curves


def predict(model, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    ys, preds, probs = [], [], []
    with torch.no_grad():
        for batch in loader:
            x, y = batch[:2]
            x = x.to(device)
            logits = model(x)
            prob = torch.softmax(logits, dim=1).cpu().numpy()
            pred = prob.argmax(axis=1)
            ys.append(y.numpy())
            preds.append(pred)
            probs.append(prob)
    return np.concatenate(ys), np.concatenate(preds), np.concatenate(probs)


def compute_metrics(y_true, y_pred, y_prob, class_names: List[str]) -> Dict[str, float]:
    metrics = {}
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=np.arange(len(class_names)), average="macro", zero_division=0)
    metrics.update({"macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f1)})
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=np.arange(len(class_names)), average="weighted", zero_division=0)
    metrics.update({"weighted_precision": float(p), "weighted_recall": float(r), "weighted_f1": float(f1)})
    try:
        metrics["macro_auc"] = float(roc_auc_score(y_true, y_prob, labels=np.arange(len(class_names)), multi_class="ovr", average="macro"))
        metrics["weighted_auc"] = float(roc_auc_score(y_true, y_prob, labels=np.arange(len(class_names)), multi_class="ovr", average="weighted"))
    except Exception:
        metrics["macro_auc"] = float("nan")
        metrics["weighted_auc"] = float("nan")
    return metrics


def per_class_report(y_true, y_pred, y_prob, class_names: List[str]) -> pd.DataFrame:
    report = classification_report(y_true, y_pred, labels=np.arange(len(class_names)), target_names=class_names, output_dict=True, zero_division=0)
    rows = []
    for i, name in enumerate(class_names):
        row = {"class": name}
        row.update(report.get(name, {}))
        try:
            binary_true = (np.asarray(y_true) == i).astype(int)
            if binary_true.sum() > 0 and binary_true.sum() < len(binary_true):
                row["auc"] = roc_auc_score(binary_true, y_prob[:, i])
            else:
                row["auc"] = np.nan
        except Exception:
            row["auc"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_arrays(model, x, y, class_names: List[str], device, out_dir: str, batch_size: int = 128, dpi: int = 600, prefix: str = "test"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    loader = DataLoader(ECGDataset(x, y), batch_size=batch_size, shuffle=False)
    y_true, y_pred, y_prob = predict(model, loader, device)
    metrics = compute_metrics(y_true, y_pred, y_prob, class_names)
    pd.DataFrame([metrics]).to_csv(Path(out_dir) / f"{prefix}_metrics.csv", index=False)
    per_class_report(y_true, y_pred, y_prob, class_names).to_csv(Path(out_dir) / f"{prefix}_per_class_report.csv", index=False)
    np.save(Path(out_dir) / f"{prefix}_y_true.npy", y_true)
    np.save(Path(out_dir) / f"{prefix}_y_pred.npy", y_pred)
    np.save(Path(out_dir) / f"{prefix}_y_prob.npy", y_prob)
    plot_confusion_matrix_fig(y_true, y_pred, class_names, str(Path(out_dir) / f"{prefix}_confusion_matrix.png"), dpi=dpi)
    plot_roc_curves(y_true, y_prob, class_names, str(Path(out_dir) / f"{prefix}_roc_curves.png"), dpi=dpi)
    return metrics
