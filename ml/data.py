import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"
LABELS = ("normal", "ad", "abuse", "privacy")


def read(name, directory=ROOT / "data"):
    with (directory / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def save(name, obj):
    OUT.mkdir(exist_ok=True)
    with (OUT / (name + ".json")).open("w", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def matrices():
    users, items = read("users"), read("items")
    u = {row["user_id"]: i for i, row in enumerate(users)}
    v = {row["item_id"]: i for i, row in enumerate(items)}
    R = np.zeros((len(users), len(items)), np.float32)
    W = np.zeros((len(users), len(users)), np.float32)
    for row in read("interactions"):
        i, j = u[row["user_id"]], v[row["item_id"]]
        if R[i, j]:
            raise ValueError("交互键重复")
        R[i, j] = 1
    for edge in read("social"):
        i, j = u[edge["src"]], u[edge["dst"]]
        if i == j or W[i, j] or not 0 < float(edge["weight"]) <= 1:
            raise ValueError("无效或重复关系")
        W[i, j] = W[j, i] = float(edge["weight"])
    return R, W
