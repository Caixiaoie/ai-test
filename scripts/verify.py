"""现场复现。使用临时目录，不会覆盖课程报告的测量快照。"""
from pathlib import Path
import os
import json
import csv
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.chdir(ROOT)
from ml import train
import numpy as np


def read(folder,key):
    return json.loads((folder/f"{key}.json").read_text(encoding="utf8"))


def check(condition,label):
    if not condition:
        raise AssertionError(label)
    print("PASS  "+label,flush=True)


def run():
    ref = ROOT/"reports"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        data = work/"data"
        subprocess.run([sys.executable,"scripts/gen_data.py","--seed","20260101","--out",str(data)],check=True)
        check(all(p.read_bytes()==(ROOT/"data"/p.name).read_bytes() for p in data.glob("*.csv")),
              "seed=20260101 再生成的 7 张表与仓库逐字节一致")
        d=train.D.load_all(data)
        train.OUT=work
        train.describe(d)
        train.moderation(d)
        train.clustering(d)
        train.supervised(d)
        train.recommend(d)
        for key in ["data","supervised","cluster","llm","recommend","cold","audit_samples","lr_search"]:
            current=read(work,key)
            expected=read(ref,key)
            if key=="data":
                for env in ("python","numpy"):
                    current.pop(env)
                    expected.pop(env)
            if key=="cluster":
                check(current["chosen"]["k"]==expected["chosen"]["k"] and all(
                    abs(a["sil"]-b["sil"])<.00001 and np.allclose(a["history"],b["history"],atol=.00001)
                    for a,b in zip(current["logs"],expected["logs"],strict=True)),"30 次聚类轨迹和轮廓系数")
            elif key=="supervised":
                check(current["held"]==expected["held"] and current["grouped_test"]==expected["grouped_test"]
                      and current["chosen"]["lr"]==expected["chosen"]["lr"]
                      and current["chosen"]["l2"]==expected["chosen"]["l2"],"有监督外层结果和学习率、L2 选择")
            elif key=="lr_search":
                check(all(np.allclose(a["loss"],b["loss"],atol=.00001) and a["macro_f1"]==b["macro_f1"]
                      for a,b in zip(current,expected,strict=True)),"60 次逻辑回归轨迹和验证 Macro-F1")
            else:
                check(current==expected,key+" 实验输出")
        scores=read(work,"recommend")["runs"][0]["scores"]
        for key in ("SocialMF_original","sign_only","SocialMF"):
            print(key, "cold P@10 =",scores[key]["cold_p@10"])
        print("审核实测",read(work,"llm")["after"])
    with (ref/"timings.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    stats=read(ref,"benchmark")
    for entry in stats["p95_ms"]:
        items=[r for r in rows if int(r["size"])==entry["size"] and r["mode"]==entry["mode"]]
        assert len(items)==entry["n"] and sum(int(r["hits"]) for r in items)==entry["hits"]
        for col in ["total","lookup","score","rank","explain","encode","other"]:
            assert abs(np.percentile([float(x[col]) for x in items],95)-entry[col])<=.000006
    check(len(rows)==720,"用原始 720 个请求重算各阶段 P95，独立测速请运行 scripts/benchmark.py")
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],check=True)
    print("验证通过。可选真实模型检查请运行 scripts/qwen_smoke.py。")


if __name__=="__main__":
    run()
