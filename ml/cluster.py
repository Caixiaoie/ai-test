import numpy as np
from ml.data import matrices, save


def kmeans(X, k, seed, rounds=100):
    if not 2 <= k <= len(X):
        raise ValueError("k 超出范围")
    centers = X[np.random.default_rng(seed).choice(len(X), k, replace=False)].copy()
    labels = np.full(len(X), -1)
    trace = []
    for _ in range(rounds):
        sq = ((X[:, None] - centers)**2).sum(axis=2)
        new = sq.argmin(1)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            rows = X[labels == j]
            if len(rows):
                centers[j] = rows.mean(0)
            else:
                centers[j] = X[sq.min(axis=1).argmax()]
        trace.append(round(float(((X - centers[labels])**2).sum()), 8))
    return labels, trace


def silhouette(distance, labels):
    groups = np.unique(labels)
    if len(groups) < 2:
        return 0.
    values = np.zeros(len(labels))
    for i, own in enumerate(labels):
        same = labels == own
        same[i] = False
        if not same.any():
            continue
        a = distance[i, same].mean()
        b = min(distance[i, labels == c].mean() for c in groups if c != own)
        values[i] = (b-a) / max(a, b, 1e-12)
    return float(values.mean())


def run():
    R, _ = matrices()
    X = R.astype(float)
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1)
    distance = np.linalg.norm(X[:, None] - X, axis=2)
    grid, summary = [], []
    for k in (2, 3, 4, 5, 6, 8):
        runs = []
        for seed in (7, 19, 42, 73, 101):
            labels, sse = kmeans(X, k, seed)
            runs.append(dict(k=k, seed=seed, sse=sse, sizes=np.bincount(labels, minlength=k).tolist(),
                             silhouette=round(silhouette(distance, labels), 7)))
        grid.extend(runs)
        scores = [r["silhouette"] for r in runs]
        summary.append(dict(k=k, mean=float(np.mean(scores)), sd=float(np.std(scores)),
                            median_seed=sorted(runs, key=lambda r: r["silhouette"])[2]["seed"]))
    best = max(summary, key=lambda r: r["mean"])
    selected = next(g for g in grid if g["k"] == best["k"] and g["seed"] == best["median_seed"])
    labels, _ = kmeans(X, selected["k"], selected["seed"])
    save("cluster_grid", grid)
    save("cluster", dict(summary=summary, selected=selected, assignments=labels.tolist()))
    print("K-Means", best)
    return grid, selected
