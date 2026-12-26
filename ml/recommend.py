import numpy as np
from ml.factors import factorize


def unit_rows(x):
    lo = x.min(axis=1, keepdims=True)
    return (x-lo) / np.maximum(x.max(axis=1, keepdims=True)-lo, 1e-9)


def neighbors(R, k=30):
    length = np.linalg.norm(R, axis=0)
    S = R.T @ R / (length[:, None] * length[None, :] + 1e-9)
    np.fill_diagonal(S, 0.)
    discard = np.argsort(S, axis=1)[:, ::-1][:, k:]
    np.put_along_axis(S, discard, 0., axis=1)
    return S


class Hybrid:
    def __init__(self, R, W):
        self.R, self.W = R, W
        self.S = neighbors(R)
        self.P, self.Q, self.loss = factorize(R, W)

    def components(self, ids):
        history, graph = self.R[ids], self.W[ids]
        item = unit_rows(history @ self.S)
        mf = unit_rows(self.P[ids] @ self.Q.T)
        social = unit_rows(graph @ self.R)
        sparse = history.sum(1, keepdims=True) < 3
        # No neighbors: fall back to the item / factor ranker.
        weight = np.where(sparse & (graph.sum(1, keepdims=True) > 0), .55, 0.)
        return (1-weight)*.8*item, (1-weight)*.2*mf, weight*social

    def score(self, ids):
        return sum(self.components(ids))
