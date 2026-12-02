# regression

Linear and logistic regression written from scratch in NumPy, trained by gradient descent, and checked against scikit-learn.

I wrote this to understand the training loop that most of machine learning is built on: predict, measure the error, take the gradient, adjust the weights, and repeat. scikit-learn is used only to load the data and as a benchmark.

## Install

```bash
git clone https://github.com/<your-username>/regression.git
cd regression
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

```bash
regression linear                       # California housing
regression logistic                     # breast cancer
regression logistic --lr 0.01 --epochs 5000
```

Each run prints test-set metrics for my model and for scikit-learn’s, and saves the training loss curve to `figures/`, named by learning rate and epochs.

The first linear run downloads the California housing data, which scikit-learn then caches. On a Mac with Python from python.org, this fails with a certificate error until you run `Install Certificates.command` in the Python folder under Applications.

## How it works

Both datasets are shuffled, split 80/20 into training and test sets, and standardised using the training set’s means and standard deviations.

**Linear regression** predicts `Xw + b` and minimises mean squared error. The gradients are

```
dL/dw = (2/n) Xᵀ(ŷ − y)
dL/db = (2/n) Σ(ŷ − y)
```

There is also a closed-form solution (`fit_closed_form`, via least squares), which the tests use to check the gradient descent.

**Logistic regression** passes `Xw + b` through a sigmoid to get a probability and minimises log loss. The gradients come out in the same form, without the 2:

```
dL/dw = (1/n) Xᵀ(p − y)
dL/db = (1/n) Σ(p − y)
```

## Results

All figures are on the test set, with a learning rate of 0.1 and 1,000 epochs unless stated.

### Linear regression: California housing

20,640 districts, eight features, predicting median house value in units of $100,000.

|         | MSE    | R²     |
|---------|--------|--------|
| Mine    | 0.4967 | 0.6374 |
| sklearn | 0.4967 | 0.6374 |

Gradient descent reaches the same answer as scikit-learn’s exact solver to four decimal places. An R² of 0.64 means a linear model explains about two thirds of the variation in prices; the typical error is about $70,000.

![Linear loss curve](figures/linear_lr0.1_epochs1000.png)

### Logistic regression: breast cancer

569 tumours, 30 features, predicting malignant or benign.

|         | Accuracy | Log loss |
|---------|----------|----------|
| Mine    | 0.9823   | 0.0601   |
| sklearn | 0.9912   | 0.0591   |

The two don’t match exactly because scikit-learn adds a penalty on large weights (L2 regularisation) by default, and mine has none.

### Overfitting

The classes in this dataset are almost perfectly separable, so without regularisation, training never settles: bigger weights keep pushing the training probabilities closer to 0 and 1, and the training loss keeps falling. Training for longer shows what that does to the test set:

| Epochs  | Training log loss | Test log loss | Test accuracy | Largest weight |
|---------|-------------------|---------------|---------------|----------------|
| 1,000   | 0.0635            | 0.0601        | 0.9823        | 0.9            |
| 200,000 | 0.0323            | 0.2474        | 0.9735        | 7.3            |

The model halves its training loss and gets four times worse on new data. It becomes more confident, so the cases it gets wrong it gets badly wrong, and log loss punishes that heavily. Stopping after 1,000 epochs works as a crude form of regularisation.

I first benchmarked against scikit-learn with its regularisation switched off (`C=1e6`). Its solver ran this to the end, and got a test accuracy of 0.9381 and a log loss of 1.89.

### Learning rate

With a learning rate of 0.001, logistic regression is still far from converged after 1,000 epochs (test accuracy 0.9027, log loss 0.2852):

![Logistic loss curve, lr 0.001](figures/logistic_lr0.001_epochs1000.png)

## Tests

```bash
pytest
```

The tests cover the metrics on inputs small enough to check by hand, check that gradient descent recovers a known line and agrees with the closed-form solution, and check that logistic regression separates an easy dataset.

## Limitations

- No regularisation, so logistic regression overfits if trained for long enough.
- Full-batch gradient descent only: every step uses the whole training set. This is fine at this size, but not at scale.
- A fixed number of epochs, with no stopping rule based on the loss.
- The sigmoid is the simple formula, which overflows (with a warning) for very negative inputs.
