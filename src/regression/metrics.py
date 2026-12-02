import numpy as np


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    error = y_pred - y_true
    return np.mean(error ** 2)
    

def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    return float(1 - ss_res / ss_tot)

def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    raise NotImplementedError

def log_loss(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Clip p_pred away from 0 and 1 before taking logs."""
    raise NotImplementedError