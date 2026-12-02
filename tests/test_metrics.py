import numpy as np

from regression.metrics import mse, r2

def test_mse_perfect_predictions():
    y = np.array([1.0, 2.0, 3.0])
    assert mse(y, y) == 0.0

def test_mse_known_value():
    # y_true = [0, 0], y_pred = [1, 3] → (1 + 9) / 2 = 5.0
    y_true = np.array([0, 0])
    y_pred = np.array([1, 3])
    assert mse(y_true, y_pred) == 5.0

def test_r2_perfect_predictions():
    # identical arrays → 1.0
    y_true = np.array([3, 5])
    y_pred = np.array([3, 5])
    assert r2(y_true, y_pred) == 1.0

def test_r2_predicting_the_mean():
    # y_true = [1, 2, 3], y_pred = [2, 2, 2] → 0.0
    y_true = np.array([1, 2 , 3])
    y_pred = np.array([2, 2, 2])
    assert r2(y_true, y_pred) == 0.0