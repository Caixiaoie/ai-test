"""逐条记录未经规则纠正的本地模型标签，以及混合审核结果。只在显式调用时加载权重。"""
from pathlib import Path
import sys
import json
from collections import Counter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ml.train import D, metrics, dump
from ml.llm_client import LLMClient
from scripts.get_model import REVISION, DIGEST


if __name__=="__main__":
    rows = D.load_all(ROOT/"data")["texts"][:200]
    client = LLMClient("gguf")
    outputs = []
    memo = {}
    for row in rows:
        text = row["text"]
        if text not in memo:
            memo[text] = client.moderate(text)
        res = memo[text]
        if res["fallback"]:
            raise RuntimeError("没有得到本地模型的有效结果，检查 llama-cpp-python 和权重")
        outputs.append({**row, "prediction": res})
    y = [r["label"] for r in rows]
    preds = [r["prediction"] for r in outputs]
    result = dict(seed=42, revision=REVISION, sha256=DIGEST, n=len(y), unique_text=len(memo),
                  raw=metrics(y,[p["model_label"] for p in preds]),
                  hybrid=metrics(y,[p["label"] for p in preds]),
                  overrides=sum(p["rule_override"] for p in preds),
                  trace=sum(t["text"][p["start"]:p["end"]]==p["evidence"] for t,p in zip(rows,preds)))
    dump("qwen",result)
    dump("qwen_detail",outputs)
    print(result)
