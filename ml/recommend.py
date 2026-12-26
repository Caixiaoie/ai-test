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

    def components(self, ids, *, neighbor_ablation=False):
        history, graph = self.R[ids], self.W[ids]
        item = unit_rows(np.einsum("ij,jk->ik", history, self.S, dtype=np.float64))
        mf = unit_rows(np.einsum("ij,kj->ik", self.P[ids], self.Q))
        sparse = history.sum(1, keepdims=True) < 3
        if neighbor_ablation:
            social = unit_rows(graph @ self.R)
            weight = np.where(sparse & (graph.sum(1, keepdims=True) > 0), .55, 0.)
            return (1-weight)*.8*item, (1-weight)*.2*mf, weight*social
        # Avoid amplifying a handful of noisy clicks in sparse histories.
        item_weight = np.where(sparse, 0., .8)
        return item_weight*item, (1-item_weight)*mf, np.zeros_like(item)

    def score(self, ids):
        return sum(self.components(ids))
