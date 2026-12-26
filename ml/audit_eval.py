import sys
from collections import Counter
from ml.data import read, save, LABELS
from ml.metrics import measure
from ml.llm_client import LLMClient


def run(backend="mock"):
    client = LLMClient(backend)
    rows = []
    for row in read("texts")[:200]:
        res = client.moderate(row["text"])
        rows.append(dict(row, result=res))
    def scores(records, field):
        return measure([LABELS.index(x["label"]) for x in records],
                       [LABELS.index(x["result"][field]) for x in records])
    valid = [x for x in rows if x["result"]["initial"]]
    traced = sum(bool(r["evidence"]) and x["text"][r["start"]:r["end"]] == r["evidence"]
                 for x in rows for r in [x["result"]])
    result = dict(backend=backend, seed=42, n=len(rows), traceable=traced,
                  sources=Counter(x["result"]["source"] for x in rows),
                  raw=scores(valid, "initial") if valid else None, final=scores(rows, "label"))
    print(result)
    save(backend, result)
    save(backend + "_examples", rows)
    return result


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "mock")
