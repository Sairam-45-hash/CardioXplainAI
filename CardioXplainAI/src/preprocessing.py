from typing import Tuple
import numpy as np
import pywt
from scipy.signal import butter, filtfilt, medfilt, resample_poly
from math import gcd


def resample_signal(signal: np.ndarray, fs: int, target_fs: int = 360) -> np.ndarray:
    if fs == target_fs:
        return np.asarray(signal, dtype=np.float32)
    g = gcd(int(fs), int(target_fs))
    up, down = target_fs // g, fs // g
    return resample_poly(signal, up, down).astype(np.float32)


def bandpass_filter(signal: np.ndarray, fs: int = 360, lowcut: float = 0.5, highcut: float = 40.0, order: int = 4) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float32)
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = min(highcut / nyq, 0.99)
    b, a = butter(order, [low, high], btype="band")
    if len(x) < max(len(a), len(b)) * 3:
        return x
    return filtfilt(b, a, x).astype(np.float32)


def remove_baseline_wander(signal: np.ndarray, fs: int = 360) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float32)
    k1 = int(0.2 * fs)
    k2 = int(0.6 * fs)
    k1 = k1 + 1 if k1 % 2 == 0 else k1
    k2 = k2 + 1 if k2 % 2 == 0 else k2
    if len(x) <= k2:
        return x - np.mean(x)
    baseline = medfilt(medfilt(x, kernel_size=max(3, k1)), kernel_size=max(3, k2))
    return (x - baseline).astype(np.float32)


def wavelet_denoise(signal: np.ndarray, wavelet: str = "db6", level: int = 4) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float32)
    if len(x) < 2 ** level:
        return x
    coeffs = pywt.wavedec(x, wavelet=wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745 if len(coeffs[-1]) else 0.0
    uthresh = sigma * np.sqrt(2 * np.log(len(x)))
    coeffs[1:] = [pywt.threshold(c, value=uthresh, mode="soft") for c in coeffs[1:]]
    y = pywt.waverec(coeffs, wavelet=wavelet)
    return y[: len(x)].astype(np.float32)


def zscore_normalize(signal: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float32)
    return ((x - np.mean(x)) / (np.std(x) + eps)).astype(np.float32)


def preprocess_signal(signal: np.ndarray, fs: int = 360, target_fs: int = 360) -> Tuple[np.ndarray, int]:
    x = resample_signal(signal, fs, target_fs)
    x = remove_baseline_wander(x, target_fs)
    x = bandpass_filter(x, target_fs)
    x = wavelet_denoise(x)
    x = zscore_normalize(x)
    return x.astype(np.float32), target_fs
