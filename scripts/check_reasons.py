"""对照训练矩阵、好友边及因子内积，复查全体用户的目录推荐与两个演示样例。"""
from pathlib import Path
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from app.service import Service
from ml.llm_client import LLMClient


def verify():
    service=Service(client=LLMClient("mock"))
    uids=list(service.users)
    R=service.R
    model=service.model
    counts=(R>0).sum(axis=0)
    same=R.T@R
    scores=model.knn.score(R)
    social=model.social.P_@model.social.Q_.T
    def normalized(row):
        return (row-row.min())/max(1e-9,float(np.ptp(row)))
    total=0
    examples=[]
    for base in range(0,len(uids),8):
        group=uids[base:base+8]
        batch=service.recommend(group,10,cache=False)
        for uid,items in zip(group,batch):
            i=service.users[uid]
            assert items==service.recommend([uid],10,cache=False)[0]
            assert len({x["item_id"] for x in items})==min(10,int((R[i]==0).sum()))
            for pos,row in enumerate(items):
                j=int(row["item_id"][1:])-1
                assert R[i,j]==0 and row["reason"]
                proof=row["proof"]
                if proof["method"]=="Hybrid":
                    assert int((model.W[i].astype(bool)&R[:,j].astype(bool)).sum())==proof["friends"]
                    assert np.isclose(float(scores[i,j]),proof["knn"],atol=.000001)
                    assert np.isclose(float(social[i,j]),proof["social"],atol=.000001)
                    score=.55*normalized(scores[i])[j]+.45*normalized(social[i])[j]
                elif proof["method"]=="Popularity":
                    score=counts[j]
                else:
                    score=scores[i,j]
                    if proof["method"]=="ItemKNN":
                        h=int(proof["reference"][1:])-1
                        assert R[i,h]==1 and int(same[h,j])==proof["common"]
                        cosine=same[h,j]/np.sqrt(counts[h]*counts[j])
                        assert np.isclose(cosine,proof["cosine"])
                    else:
                        assert score==0
                assert abs(row["score"]-score)<.00002
                total+=1
                if uid in ("u0301","u0261") and pos==0:
                    examples.append(dict(uid=uid,**row))
    service.conn.close()
    out=dict(seed=42,users=len(uids),verified=total,examples=examples)
    (ROOT/"reports/reasons.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__=="__main__":
    verify()
