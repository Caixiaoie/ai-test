import numpy as np
from baseline.ml import recommend as original
from ml.data import matrices, save
from ml.factors import factorize
from ml.ranking import holdout, evaluate
from ml.recommend import Hybrid


def run():
    R, W = matrices()
    train, test = holdout(R)
    results, users, traces = {}, {}, {}
    def collect(name, scores):
        results[name], users[name] = evaluate(train, test, scores)
        print(name, results[name])

    collect("ItemKNN", original.ItemKNN().fit(train).score(train))
    collect("MF", original.MF(epochs=40).fit(train).score(train))
    for name, alpha in (("SocialMF", .6), ("sign_only", -.6)):
        # The old implementation ADDS alpha*L*P. Negative alpha changes only that sign.
        model = original.SocialMF(epochs=40, alpha=alpha).fit(train, W)
        collect(name, model.score(train))
    P, Q, traces["dense_mf"] = factorize(train, W, alpha=0)
    collect("dense_mf", P @ Q.T)
    hybrid = Hybrid(train, W)
    traces["dense_social"] = hybrid.loss
    collect("dense_social", hybrid.P @ hybrid.Q.T)
    collect("neighbor_mix", sum(hybrid.components(np.arange(len(train)), neighbor_ablation=True)))
    collect("hybrid", hybrid.score(np.arange(len(train))))
    save("recommend", dict(seed=42, epochs=40, test_pairs=int(test.sum()), results=results, losses=traces))
    save("cold", users)
    return results


if __name__ == "__main__":
    run()
