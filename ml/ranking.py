import numpy as np


def holdout(R, seed=42):
    rng = np.random.default_rng(seed)
    train, test = R.copy(), np.zeros_like(R)
    for i, row in enumerate(R):
        idx = np.flatnonzero(row)
        if len(idx) < 2:
            continue
        rng.shuffle(idx)
        picked = idx[:max(1, int(len(idx)*.2))]
        train[i, picked], test[i, picked] = 0., 1.
    return train, test


def top(row, seen, k=10):
    return [int(j) for j in np.argsort(row)[::-1] if not seen[j]][:k]


def evaluate(train, test, scores):
    hits, cold = [], []
    for i, row in enumerate(train):
        recs = top(scores[i], row)
        hits.append(int(test[i, recs].sum()))
        if row.sum() < 3:
            cold.append(dict(user=f"u{i+1:04d}", history=np.flatnonzero(row).tolist(),
                             target=np.flatnonzero(test[i]).tolist(), top=recs, hits=hits[-1]))
    n = len(cold)
    total = sum(hits)
    count = sum(x["hits"] for x in cold)
    return dict(p10=round(total / (len(train)*10), 6), recall=round(total / float(test.sum()), 6),
                cold_p10=count/(n*10) if n else 0., cold_users=n, cold_hits=count,
                cold_targets=sum(len(x["target"]) for x in cold)), cold
