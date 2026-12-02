import math

import numpy as np

from regression.metrics import mse, r2, accuracy, log_loss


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
    y_true = np.array([1, 2, 3])
    y_pred = np.array([2, 2, 2])
    assert r2(y_true, y_pred) == 0.0


def test_accuracy():
    y_true = np.array([1, 0, 1, 1])
    y_pred = np.array([1, 0, 0, 1])
    assert accuracy(y_true, y_pred) == 0.75


def test_log_loss():
    y = np.array([1, 0])
    p = np.array([0.5, 0.5])
    assert math.isclose(log_loss(y, p), math.log(2))


def test_log_loss_clips_zero_probability():
    # a confident wrong answer should cost a lot, but not infinity
    y = np.array([1])
    p = np.array([0.0])
    assert math.isfinite(log_loss(y, p))
