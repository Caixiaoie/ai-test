from app.service import Campus
from ml.data import save, read, OUT
from collections import Counter
import numpy as np
import json


def verify():
    app = Campus()
    ids = list(app.index)
    checked = Counter()
    for start in range(0, len(ids), 32):
        group = ids[start:start+32]
        rank, _ = app.recommend(group, mode="rows")
        for uid, rows in zip(group, rank):
            i = app.index[uid]
            assert app.recommend([uid])[0][0] == rows
            assert len(set(x["item_id"] for x in rows)) == len(rows)
            checked["users"] += 1
            checked["empty"] += int(not rows)
            for row in rows:
                proof = row["proof"]
                j = int(row["item_id"][1:])-1
                model = app.model
                assert model.R[i, j] == 0 and row["owner_id"] != uid
                assert abs(row["score"] - proof["item_score"] - proof["factor_score"]) < 1e-6
                assert abs(proof["dot"]-float(model.P[i] @ model.Q[j])) < 1e-6
                if proof["source"]:
                    h = int(proof["source"][1:])-1
                    assert model.R[i, h] and proof["source"] in row["reason"]
                    a, b = model.R[:, j], model.R[:, h]
                    assert abs(float(a @ b / (np.linalg.norm(a)*np.linalg.norm(b)))-proof["cosine"]) < 1e-6
                    checked["cosine"] += 1
                else:
                    checked["factor_only"] += 1
                checked["items"] += 1
    for file in ("gguf", "mock"):
        examples = json.loads((OUT / (file+"_examples.json")).read_text("utf8"))
        for row, original in zip(examples, read("texts")[:200], strict=True):
            res = row["result"]
            assert row["text"] == original["text"]
            assert original["text"][res["start"]:res["end"]] == res["evidence"] != ""
    print(dict(checked))
    save("checks", checked)


if __name__ == "__main__":
    verify()
