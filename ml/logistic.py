"""Full-batch softmax regression. Bias has no L2 penalty."""
import numpy as np
from ml.data import LABELS


def objective(X, Y, W, b, l2):
    z = X @ W + b
    z -= z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    loss = -(Y * logp).sum() / len(X) + .5 * l2 * (W*W).sum()
    err = (np.exp(logp) - Y) / len(X)
    return float(loss), X.T @ err + l2 * W, err.sum(axis=0)


def fit(X, y, lr, l2, epochs):
    Y = np.eye(len(LABELS))[y]
    W, b = np.zeros((X.shape[1], len(LABELS))), np.zeros(len(LABELS))
    trace = []
    for step in range(epochs + 1):
        loss, dw, db = objective(X, Y, W, b, l2)
        trace.append(round(loss, 8))
        if step < epochs:
            W -= lr * dw
            b -= lr * db
    return W, b, trace
