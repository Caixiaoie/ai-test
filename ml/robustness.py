import numpy as np
from ml.data import matrices, save
from ml.ranking import holdout, evaluate
from ml.recommend import Hybrid


def run():
    r, w = matrices()
    rows = []
    for seed in (11, 23, 37, 51, 79):
        tr, te = holdout(r, seed)
        h = Hybrid(tr, w)
        for name, score in [("ItemKNN", tr @ h.S), ("dense_social", h.P @ h.Q.T),
                            ("hybrid", h.score(np.arange(len(r))))]:
            rows.append(dict(seed=seed, model=name, **evaluate(tr, te, score)[0]))
    means = {m: {k: float(np.mean([x[k] for x in rows if x["model"] == m]))
                 for k in ("p10", "cold_p10")} for m in ("ItemKNN", "dense_social", "hybrid")}
    print(means)
    save("robustness", dict(init_seed=42, runs=rows, means=means))


if __name__ == "__main__":
    run()
