from pathlib import Path
from typing import Dict, List, Tuple
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import ECGDataset
from .evaluate import compute_metrics, predict, per_class_report
from .label_mapping import get_class_names
from .losses import make_class_weights
from .model import build_model
from .utils import get_device, seed_everything, count_parameters
from .visualization import plot_confusion_matrix_fig, plot_loss_curves, plot_roc_curves, plot_fold_metrics


class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = np.inf
        self.counter = 0
        self.best_state = None

    def step(self, value: float, model: nn.Module) -> bool:
        if value < self.best - self.min_delta:
            self.best = value
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.counter += 1
        return self.counter >= self.patience


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / max(n, 1), correct / max(n, 1)


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / max(n, 1), correct / max(n, 1)


def make_loaders(x_train, y_train, x_val, y_val, batch_size: int, num_workers: int = 0):
    train_loader = DataLoader(ECGDataset(x_train, y_train), batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(ECGDataset(x_val, y_val), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def train_fold(config: Dict, x, y, train_idx, val_idx, class_names: List[str], fold: int, out_root: str, device):
    tcfg = config["training"]
    ocfg = config.get("outputs", {})
    fold_dir = Path(out_root) / f"fold_{fold}"
    ckpt_dir = fold_dir / "checkpoints"
    fig_dir = fold_dir / "figures"
    metric_dir = fold_dir / "metrics"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = x[train_idx], y[train_idx]
    x_val, y_val = x[val_idx], y[val_idx]
    max_train = tcfg.get("max_train_samples")
    if max_train and len(y_train) > max_train:
        rng = np.random.default_rng(config["project"].get("seed", 42) + fold)
        subset = rng.choice(np.arange(len(y_train)), size=int(max_train), replace=False)
        x_train, y_train = x_train[subset], y_train[subset]

    train_loader, val_loader = make_loaders(x_train, y_train, x_val, y_val, tcfg["batch_size"], tcfg.get("num_workers", 0))
    model = build_model(config, len(class_names)).to(device)
    weights = make_class_weights(y_train, len(class_names), device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(tcfg.get("label_smoothing", 0.0)))
    optimizer = torch.optim.Adam(model.parameters(), lr=float(tcfg["learning_rate"]), weight_decay=float(tcfg.get("weight_decay", 0.0)))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=float(tcfg.get("scheduler_factor", 0.1)), patience=int(tcfg.get("scheduler_patience", 10))
    )
    early = EarlyStopping(patience=int(tcfg.get("early_stopping_patience", 15)))
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}

    for epoch in range(1, int(tcfg["epochs"]) + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc = validate(model, val_loader, criterion, device)
        scheduler.step(va_loss)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        print(f"Fold {fold:02d} Epoch {epoch:03d} | train_loss={tr_loss:.4f} val_loss={va_loss:.4f} val_acc={va_acc:.4f}")
        if early.step(va_loss, model):
            print(f"Early stopping at epoch {epoch}")
            break

    if early.best_state is not None:
        model.load_state_dict(early.best_state)
    ckpt_path = ckpt_dir / "best_model.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": config, "class_names": class_names, "fold": fold}, ckpt_path)
    pd.DataFrame(history).to_csv(metric_dir / "training_history.csv", index=False)
    plot_loss_curves(history, str(fig_dir / "loss_curve.png"), dpi=ocfg.get("dpi", 600))

    val_loader = DataLoader(ECGDataset(x_val, y_val), batch_size=tcfg["batch_size"], shuffle=False)
    y_true, y_pred, y_prob = predict(model, val_loader, device)
    metrics = compute_metrics(y_true, y_pred, y_prob, class_names)
    metrics["fold"] = fold
    metrics["best_val_loss"] = float(early.best)
    metrics["parameters"] = count_parameters(model)
    pd.DataFrame([metrics]).to_csv(metric_dir / "fold_metrics.csv", index=False)
    per_class_report(y_true, y_pred, y_prob, class_names).to_csv(metric_dir / "per_class_report.csv", index=False)
    plot_confusion_matrix_fig(y_true, y_pred, class_names, str(fig_dir / "confusion_matrix.png"), dpi=ocfg.get("dpi", 600))
    plot_roc_curves(y_true, y_prob, class_names, str(fig_dir / "roc_curves.png"), dpi=ocfg.get("dpi", 600))
    return metrics, str(ckpt_path)


def run_cross_validation(config: Dict, x, y, groups=None) -> pd.DataFrame:
    seed_everything(config["project"].get("seed", 42))
    device = get_device(config["project"].get("device", "auto"))
    class_names = get_class_names(config["dataset"].get("label_mode", "aami"))
    out_root = Path(config["outputs"].get("save_dir", "outputs")) / "cv_runs"
    out_root.mkdir(parents=True, exist_ok=True)

    n_splits = int(config["training"].get("folds", 5))
    use_groups = bool(config["training"].get("use_group_kfold", True)) and groups is not None
    if use_groups:
        try:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=config["project"].get("seed", 42))
            splits = splitter.split(x, y, groups)
        except Exception:
            print("[WARN] StratifiedGroupKFold failed. Falling back to StratifiedKFold.")
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config["project"].get("seed", 42))
            splits = splitter.split(x, y)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config["project"].get("seed", 42))
        splits = splitter.split(x, y)

    rows = []
    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        metrics, _ = train_fold(config, x, y, train_idx, val_idx, class_names, fold, str(out_root), device)
        rows.append(metrics)
    df = pd.DataFrame(rows)
    df.to_csv(out_root / "cv_summary.csv", index=False)
    plot_fold_metrics(df, str(out_root / "fold_metric_trends.png"), dpi=config["outputs"].get("dpi", 600))
    summary = df.drop(columns=["fold"], errors="ignore").agg(["mean", "std"])
    summary.to_csv(out_root / "cv_mean_std.csv")
    return df


def train_single_split(config: Dict, x, y, groups=None):
    seed_everything(config["project"].get("seed", 42))
    seed = config["project"].get("seed", 42)
    out_root = Path(config["outputs"].get("save_dir", "outputs")) / "single_run"
    stratify = y
    idx = np.arange(len(y))
    train_idx, temp_idx = train_test_split(idx, test_size=config["training"].get("test_size", 0.15) + config["training"].get("val_size", 0.15), random_state=seed, stratify=stratify)
    relative_val = config["training"].get("val_size", 0.15) / (config["training"].get("test_size", 0.15) + config["training"].get("val_size", 0.15))
    val_idx, test_idx = train_test_split(temp_idx, test_size=1 - relative_val, random_state=seed, stratify=y[temp_idx])
    device = get_device(config["project"].get("device", "auto"))
    class_names = get_class_names(config["dataset"].get("label_mode", "aami"))
    metrics, ckpt = train_fold(config, x, y, train_idx, val_idx, class_names, 0, str(out_root), device)
    return metrics, ckpt, test_idx
