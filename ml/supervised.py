from itertools import product
import numpy as np
from baseline.ml.supervised import KNN, GaussianNB, DecisionTree
from ml.data import read, save, LABELS
from ml.features import split, vocabulary, encode
from ml.logistic import fit
from ml.metrics import measure


def run():
    tr, va, te = split(read("texts"))
    vocab = vocabulary(tr)
    X, y = encode(tr, vocab)
    Z, target = encode(va, vocab)
    grid = []
    for lr, l2, epochs in product((.1, .35, .8), (.001, .01, .1), (60, 180)):
        W, b, loss = fit(X, y, lr, l2, epochs)
        scores = measure(target, (Z @ W + b).argmax(1))
        grid.append(dict(lr=lr, l2=l2, epochs=epochs, validation=scores, loss=loss))
    best = max(row["validation"]["macro_f1"] for row in grid)
    feasible = [r for r in grid if r["validation"]["macro_f1"] >= best - .005]
    chosen = min(feasible, key=lambda r: (r["epochs"], -r["validation"]["macro_f1"], r["lr"]))
    config = {key: chosen[key] for key in ("lr", "l2", "epochs")}
    # Refit on train + validation only after locking the hyperparameters.
    vocab = vocabulary(tr + va)
    X, y = encode(tr + va, vocab)
    Z, target = encode(te, vocab)
    W, b, trace = fit(X, y, **config)
    result = {"LR": measure(target, (Z @ W + b).argmax(1))}
    for name, classifier in (("KNN-3", KNN(3)), ("NB", GaussianNB()), ("CART-6", DecisionTree(6))):
        result[name] = measure(target, classifier.fit(X, y).predict(Z))
    save("lr_grid", grid)
    report = dict(seed=7, labels=LABELS, counts=[len(tr), len(va), len(te)],
                  groups=[len(set(x["text"] for x in s)) for s in (tr, va, te)],
                  chosen=config, best_validation=best, validation=chosen["validation"]["macro_f1"],
                  test=result, refit_trace=trace)
    save("supervised", report)
    print("LR", config, report["validation"], best, result["LR"])
    return grid, chosen
