import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight


def make_class_weights(y, num_classes: int, device=None):
    classes = np.arange(num_classes)
    present = np.unique(y)
    weights = np.ones(num_classes, dtype=np.float32)
    if len(present) > 1:
        computed = compute_class_weight(class_weight="balanced", classes=present, y=np.asarray(y))
        for c, w in zip(present, computed):
            weights[int(c)] = float(w)
    t = torch.tensor(weights, dtype=torch.float32)
    return t.to(device) if device is not None else t
