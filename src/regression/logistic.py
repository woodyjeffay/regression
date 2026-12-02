import numpy as np

from regression.metrics import log_loss


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Squash any real number into a probability between 0 and 1."""
    return 1 / (1 + np.exp(-z))


class LogisticRegression:
    def __init__(self, lr: float = 0.1, epochs: int = 1000):
        self.lr = lr
        self.epochs = epochs
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.losses: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        """Gradient descent on log loss (binary cross-entropy)."""
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        self.losses = []

        for _ in range(self.epochs):
            # 1. predict a probability with the current w and b
            p = self.predict_proba(X)
            # 2. error = predicted probability - true label
            error = p - y
            # 3. record the log loss
            self.losses.append(log_loss(y, p))
            # 4. gradients of log loss
            grad_w = (1 / n) * X.T @ error
            grad_b = (1 / n) * error.sum()
            # 5. step each parameter against its gradient
            self.w = self.w - self.lr * grad_w
            self.b = self.b - self.lr * grad_b

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability that each row belongs to class 1."""
        z = X @ self.w + self.b
        return sigmoid(z)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Class labels (0 or 1), thresholding the probability at 0.5."""
        return (self.predict_proba(X) >= 0.5).astype(int)
