"""隐反馈推荐。统一返回分数矩阵，最后按训练矩阵排除已读。"""
import numpy as np


class Popularity:
    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (len(R), 1))


class ItemKNN:
    """余弦近邻仅在拟合时截断。同分保留教师原排序规则。"""
    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        norm = np.linalg.norm(R, axis=0)
        S = (R.T @ R) / (np.outer(norm, norm) + 1e-9)
        np.fill_diagonal(S, 0)
        for row in S:
            row[np.argsort(row)[::-1][self.topk:]] = 0
        self.S_ = S
        return self

    def score(self, R):
        return R @ self.S_


def adjacency(d):
    n = len(d["users"])
    W = np.zeros((n, n), dtype=np.float32)
    for edge in d["social"]:
        i, j = (int(edge[k][1:])-1 for k in ("src", "dst"))
        W[i, j] = W[j, i] = float(edge["weight"])
    return W


def laplacian_gradient(W, P):
    return W.sum(axis=1, keepdims=True) * P - W @ P


class MF:
    """对全矩阵平方损失、L2 惩罚之和的一半求梯度。未观测项视作弱假设的零。"""
    def __init__(self, k=16, epochs=40, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def fit(self, R):
        return self._fit(R, None, 0)

    def _fit(self, R, W, alpha):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        P = rng.normal(0, .1, (n, self.k))
        Q = rng.normal(0, .1, (m, self.k))
        self.loss_ = []
        for _ in range(self.epochs):
            E = P @ Q.T - R
            gp = E @ Q + self.lam * P
            gq = E.T @ P + self.lam * Q
            loss = (E**2).sum() + self.lam * ((P**2).sum() + (Q**2).sum())
            if W is not None:
                Lp = laplacian_gradient(W, P)
                gp += alpha * Lp
                loss += alpha * (P * Lp).sum()
            self.loss_.append(float(loss / 2))
            P -= self.lr * gp
            Q -= self.lr * gq
        self.P_, self.Q_ = P, Q
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF(MF):
    """每条无向边计一次，额外损失为 alpha/2 * sum_{i<j} w_ij ||P_i-P_j||²。"""
    def __init__(self, alpha=0.6, **params):
        super().__init__(**params)
        self.alpha = alpha

    def fit(self, R, W):
        return self._fit(R, W, self.alpha)


def sign_only(R, W, epochs=40, seed=42):
    """消融实验。完整保留原始 SGD 顺序、正样本与步长，只将社交更新改为减法。"""
    rng = np.random.default_rng(seed)
    P = rng.normal(0, .1, (len(R), 16))
    Q = rng.normal(0, .1, (R.shape[1], 16))
    for _ in range(epochs):
        for i in range(len(R)):
            for j in np.flatnonzero(R[i]):
                err = R[i,j] - P[i] @ Q[j]
                P[i] += .01 * (err * Q[j] - .05 * P[i])
                Q[j] += .01 * (err * P[i] - .05 * Q[j])
            if W[i].any():
                P[i] -= .01 * .6 * (W[i][:, None] * (P[i] - P)).sum(axis=0)
    return P @ Q.T


def scale(S):
    X = S - S.min(axis=1, keepdims=True)
    return X / np.maximum(X.max(axis=1, keepdims=True), 1e-9)


class Hybrid:
    """活跃用户按近邻排序。稀疏用户混合近邻与社交分解，无行为且孤立则按热度。"""
    def fit(self, R, W):
        self.R = R
        self.W = W
        self.knn = ItemKNN().fit(R)
        self.social = SocialMF().fit(R, W)
        self.pop = R.sum(axis=0)
        self.cold = R.sum(axis=1) < 3
        self.isolated = (R.sum(axis=1) == 0) & (W.sum(axis=1) == 0)
        return self

    def batch(self, ids):
        ids = np.asarray(ids, dtype=int)
        K = np.einsum("bi,ij->bj", self.R[ids], self.knn.S_, optimize=False)
        M = np.einsum("bi,ji->bj", self.social.P_[ids], self.social.Q_, optimize=False)
        mix = .55 * scale(K) + .45 * scale(M)
        scores = np.where(self.cold[ids, None], mix, K)
        scores[self.isolated[ids]] = self.pop
        return scores, K, M

    def score(self, R):
        return self.batch(np.arange(len(R)))[0]


def candidates(history, scores, k):
    order = np.argsort(scores)[::-1]
    return order[history[order] == 0][:k]


def evaluate(train, test, scores, k=10):
    hits = np.array([test[i, candidates(row, scores[i], k)].sum()
                     for i, row in enumerate(train)])
    cold = train.sum(axis=1) < 3
    return {"p@10": round(float(hits.sum()) / (len(train)*k), 4),
            "r@10": round(float(hits.sum()) / max(1, float(test.sum())), 4),
            "cold_p@10": round(float(hits[cold].sum()) / max(1, int(cold.sum())*k), 4),
            "cold_hits": int(hits[cold].sum()), "cold_users": int(cold.sum()),
            "cold_targets": int(test[cold].sum()), "hits": int(hits.sum())}

