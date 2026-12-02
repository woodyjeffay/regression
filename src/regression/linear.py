import numpy as np


class LinearRegression:
    def __init__(self, lr: float = 0.1, epochs: int = 1000):
        # learning rate
        self.lr = lr
        self.epochs = epochs
        self.w: np.ndarray | None = None   # one weight per feature
        self.b: float = 0.0                # intercept
        self.losses: list[float] = []      # training loss after each epoch

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        """Gradient descent on mean squared error."""
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        self.losses = []

        for _ in range(self.epochs):
            # 1. predict with current w and b
            y_pred = X @ self.w + self.b
            # 2. error = prediction - y
            error = y_pred - y
            # 3. append mean squared error to self.losses
            self.losses.append(float(np.mean(error ** 2)))
            # 4. gradients of MSE
            grad_w = (2 / n) * X.T @ error
            grad_b = (2 / n) * error.sum()

            # 5. step each parameter against its gradient, scaled by self.lr
            self.w = self.w - (self.lr * grad_w)
            self.b = self.b - (self.lr * grad_b)

        return self

    def fit_closed_form(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        """Solve the normal equations directly, as a check on fit()."""
        # get number of n points
        n = len(X)
        # concatenate X with a column of ones same length
        X_b = np.c_[np.ones((n, 1)), X]
        # coefs is ordinary least squares
        coefs, *_ = np.linalg.lstsq(X_b, y, rcond=None)
        # b is 0th coefficient
        self.b = coefs[0]
        self.w = coefs[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b
