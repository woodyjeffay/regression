import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # write files, don't open windows
import matplotlib.pyplot as plt
from sklearn import linear_model

from regression import data, metrics
from regression.linear import LinearRegression
from regression.logistic import LogisticRegression


def run_linear(lr: float, epochs: int) -> list[float]:
    ds = data.load("housing")
    mine = LinearRegression(lr=lr, epochs=epochs).fit(ds.X_train, ds.y_train)
    ref = linear_model.LinearRegression().fit(ds.X_train, ds.y_train)

    print(f"{'':<10}{'MSE':>10}{'R²':>10}")
    for label, model in [("mine", mine), ("sklearn", ref)]:
        pred = model.predict(ds.X_test)
        print(f"{label:<10}{metrics.mse(ds.y_test, pred):>10.4f}"
              f"{metrics.r2(ds.y_test, pred):>10.4f}")
    return mine.losses


def run_logistic(lr: float, epochs: int) -> list[float]:
    ds = data.load("cancer")
    mine = LogisticRegression(lr=lr, epochs=epochs).fit(ds.X_train, ds.y_train)
    # scikit-learn's defaults, which include mild L2 regularisation
    ref = linear_model.LogisticRegression(max_iter=5000).fit(ds.X_train, ds.y_train)

    print(f"{'':<10}{'Accuracy':>10}{'Log loss':>10}")
    for label, model, proba in [
        ("mine", mine, mine.predict_proba(ds.X_test)),
        ("sklearn", ref, ref.predict_proba(ds.X_test)[:, 1]),
    ]:
        pred = model.predict(ds.X_test)
        print(f"{label:<10}{metrics.accuracy(ds.y_test, pred):>10.4f}"
              f"{metrics.log_loss(ds.y_test, proba):>10.4f}")
    return mine.losses


def save_loss_plot(losses: list[float], task: str, lr: float, epochs: int) -> Path:
    out = Path("figures") / f"{task}_lr{lr}_epochs{epochs}.png"
    out.parent.mkdir(exist_ok=True)
    fig, ax = plt.subplots()
    ax.plot(losses)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.set_title(f"{task.capitalize()} regression (lr={lr}, {epochs:,} epochs)")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Regression from scratch")
    parser.add_argument("task", choices=["linear", "logistic"])
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()

    runner = run_linear if args.task == "linear" else run_logistic
    losses = runner(args.lr, args.epochs)
    print(f"Loss curve saved to {save_loss_plot(losses, args.task, args.lr, args.epochs)}")
