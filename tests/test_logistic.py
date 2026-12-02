import math

import numpy as np

from regression.logistic import LogisticRegression, sigmoid


def test_sigmoid_zero():
    assert sigmoid(0) == 0.5


def test_large_sigmoid():
    assert math.isclose(sigmoid(20), 1, abs_tol=1e-6)


def test_large_negative_sigmoid():
    assert math.isclose(sigmoid(-20), 0, abs_tol=1e-6)


def test_separates_easy_data():
    X = np.array([-3, -2, -1, 1, 2, 3]).reshape(-1, 1)
    y = np.array([0, 0, 0, 1, 1, 1])
    model = LogisticRegression(lr=0.1, epochs=5000).fit(X, y)
    assert np.array_equal(model.predict(X), y)
