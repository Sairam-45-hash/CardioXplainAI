from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .data_download import MITBIH_RECORDS, download_mitbih, get_available_records, load_annotation, load_record, select_channel
from .label_mapping import get_class_names, label_to_index, map_label
from .preprocessing import preprocess_signal
from .segmentation import extract_segments_from_annotations


class ECGDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, return_index: bool = False):
        self.x = x.astype(np.float32)
        self.y = y.astype(np.int64)
        self.return_index = return_index

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        xt = torch.tensor(self.x[idx], dtype=torch.float32)
        yt = torch.tensor(self.y[idx], dtype=torch.long)
        if self.return_index:
            return xt, yt, idx
        return xt, yt


def build_mitbih_segments(
    data_dir: str = "data/raw/mitdb",
    processed_dir: str = "data/processed",
    label_mode: str = "aami",
    segment_length: int = 180,
    channel_preference: str = "MLII",
    target_fs: int = 360,
    records: Optional[List[str]] = None,
    download_if_missing: bool = True,
    max_records: Optional[int] = None,
) -> Dict[str, str]:
    data_path = Path(data_dir)
    if download_if_missing and not list(data_path.glob("*.hea")):
        download_mitbih(data_dir=data_dir, records=records)

    recs = records or get_available_records(data_dir)
    if not recs:
        raise RuntimeError("No MIT-BIH records found. Run download or check data_dir.")
    if max_records:
        recs = recs[: int(max_records)]

    class_names = get_class_names(label_mode)
    all_x, all_y, all_groups, all_symbols, all_peaks = [], [], [], [], []

    for rid in tqdm(recs, desc="Building MIT-BIH segments"):
        try:
            record = load_record(data_dir, rid)
            ann = load_annotation(data_dir, rid)
            ch = select_channel(record, channel_preference)
            raw = record.p_signal[:, ch]
            fs = int(record.fs)
            sig, new_fs = preprocess_signal(raw, fs=fs, target_fs=target_fs)
            samples = ann.sample
            if fs != target_fs:
                samples = np.round(samples * (target_fs / fs)).astype(int)
            segs, symbols, peaks = extract_segments_from_annotations(sig, samples, ann.symbol, segment_length)
            for seg, sym, peak in zip(segs, symbols, peaks):
                mapped = map_label(sym, label_mode)
                if mapped is None:
                    continue
                all_x.append(seg)
                all_y.append(label_to_index(mapped, label_mode))
                all_groups.append(rid)
                all_symbols.append(sym)
                all_peaks.append(peak)
        except Exception as exc:
            print(f"[WARN] skipped record {rid}: {exc}")

    if not all_x:
        raise RuntimeError("No segments extracted. Check records and label mapping.")

    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    x = np.stack(all_x).astype(np.float32)
    y = np.asarray(all_y, dtype=np.int64)
    groups = np.asarray(all_groups)
    meta = pd.DataFrame({"record": all_groups, "symbol": all_symbols, "peak": all_peaks, "label": [class_names[i] for i in y], "label_id": y})

    np.save(out / f"mitbih_{label_mode}_x.npy", x)
    np.save(out / f"mitbih_{label_mode}_y.npy", y)
    np.save(out / f"mitbih_{label_mode}_groups.npy", groups)
    meta.to_csv(out / f"mitbih_{label_mode}_meta.csv", index=False)

    return {
        "x": str(out / f"mitbih_{label_mode}_x.npy"),
        "y": str(out / f"mitbih_{label_mode}_y.npy"),
        "groups": str(out / f"mitbih_{label_mode}_groups.npy"),
        "meta": str(out / f"mitbih_{label_mode}_meta.csv"),
    }


def load_processed(processed_dir: str = "data/processed", label_mode: str = "aami") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    p = Path(processed_dir)
    x_path = p / f"mitbih_{label_mode}_x.npy"
    y_path = p / f"mitbih_{label_mode}_y.npy"
    g_path = p / f"mitbih_{label_mode}_groups.npy"
    if not x_path.exists() or not y_path.exists() or not g_path.exists():
        raise FileNotFoundError("Processed arrays missing. Run preprocessing first.")
    return np.load(x_path), np.load(y_path), np.load(g_path, allow_pickle=True)
