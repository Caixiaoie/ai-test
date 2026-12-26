from collections import Counter
from datetime import datetime
import platform
import numpy as np

from ml.data import read, save, matrices, LABELS


def inspect():
    r, w = matrices()
    texts = read("texts")
    a, b = Counter(x["label"] for x in texts), Counter(x["intent"] for x in texts)
    n = len(texts)
    p = sum(x["intent"] == x["label"] for x in texts) / n
    expected = sum(a[k] * b[k] for k in LABELS) / n**2
    inter = read("interactions")
    ctx = read("context")
    for x, c in zip(inter, ctx, strict=True):
        moment = datetime.fromisoformat(x["ts"])
        if (any(x[col] != c[col] for col in ("user_id", "item_id", "hour", "device"))
                or int(c["is_weekend"]) != int(moment.weekday() >= 5)
                or int(c["is_evening"]) != int(moment.hour >= 18)):
            raise ValueError(f"情境错位 {x}")
    report = dict(seed=20260101, python=platform.python_version(), numpy=np.__version__,
                  users=len(r), items=r.shape[1], edges=int((w > 0).sum() // 2),
                  interactions=int(r.sum()), noise=sum(int(x["is_noise"]) for x in inter),
                  contexts=len(ctx), texts=n, unique=len(set(x["text"] for x in texts)),
                  sources=Counter(x["label_source"] for x in texts), labels=a, intent=b,
                  agreement=p, kappa=(p-expected)/(1-expected),
                  wrong_weekend=sum(x["is_weekend"] != x["is_evening"] for x in ctx))
    save("quality", report)
    return report


if __name__ == "__main__":
    print(inspect())
