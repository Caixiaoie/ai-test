"""Same 8 users per round for every mode. Keep the HTTP connection alive."""
from http.client import HTTPConnection
import csv
import json
import platform
import random
from threading import Thread
from time import perf_counter
from app.main import server
from ml.data import OUT, save
import numpy as np


def query(client, ids):
    if len(ids) == 1:
        client.request("GET", "/api/recommend?user_id="+ids[0])
    else:
        client.request("POST", "/api/recommend/batch", json.dumps(dict(user_ids=ids)),
                       {"Content-Type": "application/json"})
    res = client.getresponse()
    data = res.read()
    if res.status != 200:
        raise RuntimeError(data)
    return data, res.getheader("X-Timing")


def trial(client, group, batch):
    t = perf_counter()
    raw = [query(client, group)] if batch else [query(client, [u]) for u in group]
    elapsed = 1000*(perf_counter()-t)
    timings = [json.loads(h) for _, h in raw]
    parts = {key: sum(row[key] for row in timings) for key in ("lookup", "score", "rank_explain", "encode")}
    parts["other"] = elapsed-sum(parts.values())
    parts["total"] = elapsed
    records = json.loads(raw[0][0]) if batch else [json.loads(body) for body, _ in raw]
    return records, parts


def run(n=120):
    rng = random.Random(42)
    groups = [[f"u{i:04d}" for i in rng.sample(range(1,321), 8)] for _ in range(n)]
    samples, reference = [], []
    with server(0) as host:
        thread = Thread(target=host.serve_forever, daemon=True)
        thread.start()
        client = HTTPConnection(*host.server_address, timeout=20)
        try:
            for mode, batch in (("full",False), ("rows",False), ("batch",True), ("cached",True)):
                host.mode = mode
                for i in range(10):
                    trial(client, groups[i], batch)
                if mode == "cached":
                    for i in range(1, 321, 32):
                        query(client, [f"u{x:04d}" for x in range(i, i+32)])
                for index, group in enumerate(groups):
                    records, result = trial(client, group, batch)
                    if mode == "full":
                        reference.append(records)
                    elif records != reference[index]:
                        raise AssertionError((mode, index))
                    samples.append(dict(mode=mode, index=index, **result))
        finally:
            client.close()
            host.shutdown()
            thread.join()
    with (OUT / "latency.csv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=samples[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(samples)
    p95 = {mode: {key: round(float(np.percentile([s[key] for s in samples if s["mode"]==mode], 95)),4)
                  for key in result} for mode in ("full", "rows", "batch", "cached")}
    print(p95)
    save("benchmark", dict(seed=42, groups=n, users_per_group=8, unit="ms", platform=platform.platform(),
                           python=platform.python_version(), numpy=np.__version__, p95=p95))


if __name__ == "__main__":
    run()
