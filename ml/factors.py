"""Half squared error, half ridge, plus alpha/2 times the ordered edge sum."""
import numpy as np


def step(R, W, P, Q, alpha=.6, lam=.05):
    err = P @ Q.T - R
    lap = W.sum(1, keepdims=True) * P - W @ P
    loss = .5 * ((err**2).sum() + lam * ((P**2).sum() + (Q**2).sum())) + alpha * (P*lap).sum()
    return float(loss), err @ Q + lam*P + 2*alpha*lap, err.T @ P + lam*Q


def factorize(R, W, alpha=.6, seed=42, epochs=40):
    rng = np.random.default_rng(seed)
    P = rng.normal(0., .1, (len(R), 16))
    Q = rng.normal(0., .1, (R.shape[1], 16))
    graph = W.astype(float)
    losses = []
    for _ in range(epochs):
        loss, dp, dq = step(R, graph, P, Q, alpha)
        P -= .01*dp
        Q -= .01*dq
        losses.append(round(loss, 6))
    return P, Q, losses
