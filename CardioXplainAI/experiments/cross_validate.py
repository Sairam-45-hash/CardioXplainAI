from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.utils import load_config
from src.dataset import load_processed
from src.train import run_cross_validation

if __name__ == "__main__":
    cfg = load_config("config.yaml")
    x, y, groups = load_processed(cfg["dataset"].get("processed_dir", "data/processed"), cfg["dataset"].get("label_mode", "aami"))
    print(run_cross_validation(cfg, x, y, groups))
