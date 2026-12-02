import numpy as np

from regression.linear import LinearRegression


def test_recovers_known_line():
    X = np.linspace(-1, 1, 50).reshape(-1, 1)
    y = 2 * X[:, 0] + 1                      # no noise, so the answer is exact
    model = LinearRegression(lr=0.1, epochs=2000).fit(X, y)
    assert np.allclose(model.w, [2.0], atol=1e-3)
    assert np.isclose(model.b, 1.0, atol=1e-3)


def test_gradient_descent_matches_closed_form():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = X @ np.array([1.5, -2.0, 0.5]) + 0.3 + rng.normal(scale=0.1, size=200)
    gd = LinearRegression(lr=0.1, epochs=5000).fit(X, y)
    cf = LinearRegression().fit_closed_form(X, y)
    assert np.allclose(gd.w, cf.w, atol=1e-3)
    assert np.isclose(gd.b, cf.b, atol=1e-3)
