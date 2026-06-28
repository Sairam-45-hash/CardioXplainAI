from typing import List, Tuple
import numpy as np
from scipy.signal import find_peaks


def detect_r_peaks(signal: np.ndarray, fs: int = 360, distance_sec: float = 0.25, prominence: float = 0.4) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float32)
    distance = max(1, int(distance_sec * fs))
    height = np.mean(x) + 0.5 * np.std(x)
    peaks, _ = find_peaks(x, distance=distance, prominence=prominence * np.std(x), height=height)
    return peaks.astype(int)


def extract_beat_segment(signal: np.ndarray, r_peak: int, segment_length: int = 180) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float32)
    left = segment_length // 2
    right = segment_length - left
    start = int(r_peak) - left
    end = int(r_peak) + right
    if start < 0 or end > len(x):
        return None
    return x[start:end].astype(np.float32)


def extract_segments_from_annotations(signal: np.ndarray, sample_indices: List[int], symbols: List[str], segment_length: int = 180) -> Tuple[np.ndarray, List[str], np.ndarray]:
    segments, labels, peaks = [], [], []
    for p, s in zip(sample_indices, symbols):
        seg = extract_beat_segment(signal, int(p), segment_length)
        if seg is None or len(seg) != segment_length:
            continue
        segments.append(seg)
        labels.append(s)
        peaks.append(int(p))
    if not segments:
        return np.empty((0, segment_length), dtype=np.float32), [], np.empty((0,), dtype=int)
    return np.stack(segments).astype(np.float32), labels, np.asarray(peaks, dtype=int)
