import numpy as np
from ml.data import LABELS


def split(texts, seed=7):
    """All duplicates of one sentence belong to the same partition."""
    groups = sorted({t["text"] for t in texts})
    order = np.random.default_rng(seed).permutation(groups)
    train, valid, test = np.split(order, [int(.6*len(order)), int(.8*len(order))])
    return tuple([row for row in texts if row["text"] in set_g]
                 for set_g in map(set, (train, valid, test)))


def tokens(text):
    return set(text) | {text[i:i+2] for i in range(len(text)-1)}


def vocabulary(rows):
    return {w: i for i, w in enumerate(sorted(set().union(*(tokens(x["text"]) for x in rows))))}


def encode(rows, vocab):
    X = np.zeros((len(rows), len(vocab)))
    for i, row in enumerate(rows):
        for w in tokens(row["text"]):
            if w in vocab:
                X[i, vocab[w]] = 1
    return X, np.array([LABELS.index(x["label"]) for x in rows])
