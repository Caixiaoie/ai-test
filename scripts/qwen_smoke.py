"""仅核对离线模型加载、四类示例与证据定位。此小样本不是精度评估。"""
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ml.llm_client import LLMClient
from scripts.get_model import DIGEST, REVISION

samples=["周五下午三点，图书馆一楼有读书会，欢迎带一本喜欢的书来交流。",
         "想了解本周图书馆自习安排的同学，请加微信领取资料。",
         "这道题你都不会，滚出去！","我把同学手机号放这了，大家来看看。"]
if __name__=="__main__":
    client=LLMClient("gguf")
    results=[]
    for sample in samples:
        res=client.moderate(sample)
        print(res)
        assert not res["fallback"] and res["source"]=="gguf", "本次未使用本地模型"
        assert sample[res["start"]:res["end"]]==res["evidence"]
        results.append(dict(text=sample,**res))
    (ROOT/"reports/qwen_samples.json").write_text(json.dumps(
        dict(model=client.model,revision=REVISION,sha256=DIGEST,seed=42,rows=results),
        ensure_ascii=False,indent=2)+"\n",encoding="utf8")
