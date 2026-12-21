import numpy as np


def rmse(y_true, y_pred, clip: bool = True) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if clip:
        y_pred = np.clip(y_pred, 1.0, 5.0)
    return float(np.sqrt(np.mean(np.square(y_true - y_pred))))
