import argparse
from pathlib import Path
import numpy as np
import torch

from src.dataset import build_mitbih_segments, load_processed
from src.evaluate import evaluate_arrays
from src.explainability import explain_sample
from src.label_mapping import get_class_names
from src.model import build_model
from src.train import run_cross_validation, train_single_split
from src.utils import load_config, seed_everything, get_device


def cmd_preprocess(config):
    dcfg = config["dataset"]
    paths = build_mitbih_segments(
        data_dir=dcfg.get("data_dir", "data/raw/mitdb"),
        processed_dir=dcfg.get("processed_dir", "data/processed"),
        label_mode=dcfg.get("label_mode", "aami"),
        segment_length=int(dcfg.get("segment_length", 180)),
        channel_preference=dcfg.get("channel_preference", "MLII"),
        target_fs=int(dcfg.get("target_sampling_rate", 360)),
        records=dcfg.get("records"),
        max_records=dcfg.get("max_records"),
    )
    print("Processed files:")
    for k, v in paths.items():
        print(f"  {k}: {v}")


def cmd_train(config, cv: bool):
    dcfg = config["dataset"]
    x, y, groups = load_processed(dcfg.get("processed_dir", "data/processed"), dcfg.get("label_mode", "aami"))
    if cv:
        df = run_cross_validation(config, x, y, groups)
        print(df)
    else:
        metrics, ckpt, test_idx = train_single_split(config, x, y, groups)
        np.save(Path(config["outputs"].get("save_dir", "outputs")) / "single_run" / "test_indices.npy", test_idx)
        print("Single-split validation metrics:", metrics)
        print("Checkpoint:", ckpt)


def load_checkpoint(config, checkpoint):
    ckpt = torch.load(checkpoint, map_location="cpu")
    class_names = ckpt.get("class_names", get_class_names(config["dataset"].get("label_mode", "aami")))
    model = build_model(ckpt.get("config", config), len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    return model, class_names


def cmd_evaluate(config, checkpoint):
    dcfg = config["dataset"]
    x, y, _ = load_processed(dcfg.get("processed_dir", "data/processed"), dcfg.get("label_mode", "aami"))
    model, class_names = load_checkpoint(config, checkpoint)
    device = get_device(config["project"].get("device", "auto"))
    model.to(device)
    out_dir = Path(config["outputs"].get("save_dir", "outputs")) / "evaluation"
    metrics = evaluate_arrays(model, x, y, class_names, device, str(out_dir), batch_size=config["training"].get("batch_size", 64), dpi=config["outputs"].get("dpi", 600))
    print(metrics)


def cmd_explain(config, checkpoint, sample_id):
    dcfg = config["dataset"]
    x, y, _ = load_processed(dcfg.get("processed_dir", "data/processed"), dcfg.get("label_mode", "aami"))
    idx = int(sample_id)
    model, class_names = load_checkpoint(config, checkpoint)
    device = get_device(config["project"].get("device", "auto"))
    model.to(device)
    out_dir = Path(config["outputs"].get("save_dir", "outputs")) / "explanations"
    result = explain_sample(model, x[idx], class_names, str(out_dir), sample_id=f"sample_{idx}", dpi=config["outputs"].get("dpi", 600))
    print("True label:", class_names[int(y[idx])])
    print("Predicted label:", class_names[result["target_class"]])
    print("Probabilities:", result["probabilities"])
    print("Mean TCN attention contribution:", float(result["alpha"].mean()))


def main():
    parser = argparse.ArgumentParser(description="CardioXplainAI ECG abnormality recognition")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--stage", required=True, choices=["preprocess", "train", "evaluate", "explain"])
    parser.add_argument("--cv", type=int, default=1, help="Use 5-fold CV for training when 1; single split when 0")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--sample_id", default="0")
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(config["project"].get("seed", 42))
    if args.stage == "preprocess":
        cmd_preprocess(config)
    elif args.stage == "train":
        cmd_train(config, bool(args.cv))
    elif args.stage == "evaluate":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for evaluate")
        cmd_evaluate(config, args.checkpoint)
    elif args.stage == "explain":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for explain")
        cmd_explain(config, args.checkpoint, args.sample_id)


if __name__ == "__main__":
    main()
