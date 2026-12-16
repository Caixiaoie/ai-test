"""从项目根目录执行 python ml/train.py --all。实验协议固定，在线服务配置不会改变离线测评。"""
import argparse
import json
import os
import platform
from collections import Counter
from itertools import product
from pathlib import Path
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from ml import data as D, supervised as SV, cluster, recommend as RC, llm_client
from baseline.ml import recommend as original
from baseline.ml.llm_client import LLMClient as OldClient

OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)


def dump(name, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    (OUT / (name + ".json")).write_text(text + "\n", encoding="utf8")
    print("reports/" + name + ".json")


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    f = []
    for c in np.unique(y):
        f.append(2 * ((y == c) & (p == c)).sum() / ((y == c).sum() + (p == c).sum()))
    return dict(accuracy=round(float((y == p).mean()), 5), macro_f1=round(float(np.mean(f)), 5))


def describe(d):
    t = d["texts"]
    ref = {r["text_id"]: r["template_intent"] for r in D._read(ROOT/"data/reference.csv")}
    a, b = Counter(r["label"] for r in t), Counter(ref.values())
    agree = sum(ref[r["text_id"]] == r["label"] for r in t)
    n = len(t)
    pe = sum(a[c]*b[c] for c in a)/n**2
    ca = Counter(r["user_id"] for r in d["inter"])
    alignment = sum(all(r[k] == ctx[k] for k in ("user_id","item_id","hour","device"))
                    and int(ctx["is_evening"]) == (int(r["hour"])>=18)
                    and int(ctx["is_weekend"]) == (datetime.fromisoformat(r["ts"]).weekday()>=5)
                    for r,ctx in zip(d["inter"], d["context"]))
    dump("data", dict(seed=20260101, python=platform.python_version(), numpy=np.__version__,
         rows={k:len(v) for k,v in d.items()}, labels=a, intent=b, unique_text=len({r["text"] for r in t}),
         source=Counter(r["label_source"] for r in t), agree=agree, agreement=agree/n, chance=pe,
         kappa=(agree/n-pe)/(1-pe), noise=sum(int(r["is_noise"]) for r in d["inter"]),
         aligned=alignment, empty_users=len(d["users"])-len(ca), full_users=sum(x==60 for x in ca.values()),
         distinct_pairs=len({(r["user_id"],r["item_id"]) for r in d["inter"]}),
         evening=sum(int(r["is_evening"]) for r in d["context"]),
         weekend=sum(int(r["is_weekend"]) for r in d["context"])))


def supervised(d):
    # 保留外层与教师相同的测试行。各次内层划分只从剩余 675 条取样。
    rows, test = D.train_test_split(d["texts"], .25, seed=7)
    logs, table = [], []
    for lr,l2 in product((.1,.3,.6,1.),(0,.001,.01,.05,.1)):
        vals, losses = [], []
        for seed in (11,23,37):
            tr, va = D.train_test_split(rows,.2,seed)
            X,y,v,c = D.build_text_matrix(tr)
            V,z,*_ = D.build_text_matrix(va,v,c)
            m = SV.LogisticRegression(lr=lr,l2=l2,epochs=200).fit(X,y)
            metric = metrics(z,m.predict(V))
            nll = float(-np.log(m.predict_proba(V)[np.arange(len(z)),z].clip(1e-15)).mean())
            vals.append(metric["macro_f1"])
            losses.append(nll)
            logs.append(dict(lr=lr,l2=l2,seed=seed,train=len(tr),valid=len(va),
                             **metric,nll=nll,loss=[round(q,8) for q in m.loss_]))
        table.append(dict(lr=lr,l2=l2,mean=float(np.mean(vals)),std=float(np.std(vals)),nll=float(np.mean(losses))))
    best = max(table,key=lambda r:r["mean"])
    chosen = min((r for r in table if r["mean"] >= best["mean"]-.005),key=lambda r:(r["nll"],r["std"]))
    X,y,v,c = D.build_text_matrix(rows)
    T,z,*_ = D.build_text_matrix(test,v,c)
    models = {"logreg":SV.LogisticRegression(lr=chosen["lr"],l2=chosen["l2"],epochs=200),
              "knn5":SV.KNN(5),"nb":SV.GaussianNB(),"cart6":SV.DecisionTree(6)}
    held = {name:metrics(z,m.fit(X,y).predict(T)) for name,m in models.items()}
    # 附加评估，同一原文只允许出现在一侧。参数固定，不用于调参。
    keys = sorted({t["text"] for t in d["texts"]})
    _,group_keys = D.train_test_split(keys,.25,7)
    tr = [r for r in d["texts"] if r["text"] not in group_keys]
    te = [r for r in d["texts"] if r["text"] in group_keys]
    X,y,v,c = D.build_text_matrix(tr)
    T,z,*_ = D.build_text_matrix(te,v,c)
    stress = metrics(z,models["logreg"].fit(X,y).predict(T))
    dump("supervised",dict(seed=7,train=len(rows),test=len(test),grid=table,peak=best,chosen=chosen,
         held=held,seen=sum(t["text"] in {r["text"] for r in rows} for t in test),
         grouped_test=dict(n=len(te),**stress)))
    dump("lr_search",logs)
    curve("lr", [(f"lr={r['lr']}",r["loss"]) for r in logs if r["l2"]==chosen["l2"] and r["seed"]==11],
          f"训练目标函数   L2 = {chosen['l2']}   seed = 11")


def curve(key, series, title):
    """用实际训练轨迹导出可直接打开的 SVG，横坐标从第一次记录开始。"""
    y = [v for _,a in series for v in a]
    lo,hi,n = min(y),max(y),max(len(a) for _,a in series)
    colors = ['#007a72','#e4782c','#365bb5','#ad426e','#605495','#73801b']
    s = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 315" font-family="Microsoft YaHei,Arial,sans-serif" font-size="15" fill="#254059">',
         '<rect width="100%" height="100%" fill="white"/>',f'<text x="62" y="24">{title}</text>']
    for i in range(5):
        h=50+i*47
        s.append(f'<path stroke="#dce5eb" d="M65 {h} H738"/><text x="4" y="{h+5}">{hi-(hi-lo)*i/4:.2f}</text>')
        step=round((n-1)*i/4)
        s.append(f'<text x="{65+670*step/max(1,n-1)}" y="260" text-anchor="middle">{step+1}</text>')
    for j,(label,a) in enumerate(series):
        points=" ".join(f"{65+670*i/max(n-1,1):.1f},{50+188*(hi-v)/max(1e-12,hi-lo):.2f}" for i,v in enumerate(a))
        s.append(f'<polyline fill="none" stroke="{colors[j]}" stroke-width="2.6" points="{points}"/>')
        s.append(f'<text x="{65+j*100}" y="296" fill="{colors[j]}" font-weight="bold">{label}</text>')
    s.append('<text x="673" y="296">迭代轮次</text></svg>')
    (OUT/(key+".svg")).write_text("".join(s),encoding="utf8")


def matrix(d):
    return D.build_matrix(d["inter"],len(d["users"]),len(d["items"]))


def clustering(d):
    R=matrix(d)
    X=R/(np.linalg.norm(R,axis=1,keepdims=True)+1e-9)
    logs,table,series=[],[],[]
    for k in (2,3,4,5,6,8):
        group=[]
        for seed in (11,23,37,42,59):
            history=[]
            labels,_,sse=cluster.kmeans(X,k,seed,history=history)
            a=dict(k=k,seed=seed,sil=cluster.silhouette(X,labels),sse=float(sse),
                   counts=np.bincount(labels,minlength=k).tolist(),history=history)
            logs.append(a)
            group.append(a)
            if seed==42:
                series.append((f"k={k}",history))
        vals=[r["sil"] for r in group]
        table.append(dict(k=k,mean=float(np.mean(vals)),std=float(np.std(vals)),
                          mean_sse=float(np.mean([r["sse"] for r in group])),
                          smallest=min(min(r["counts"]) for r in group)))
    choice=max(table,key=lambda r:r["mean"]-r["std"])
    run=min((r for r in logs if r["k"]==choice["k"]),key=lambda r:r["sse"])
    dump("cluster",dict(grid=table,chosen=choice,run=run,peak=max(logs,key=lambda r:r["sil"]),logs=logs))
    curve("cluster",series,"簇内平方和 SSE   seed = 42")


def leave_out(R,seed):
    rng=np.random.default_rng(seed)
    test=np.zeros_like(R)
    for i,row in enumerate(R):
        idx=np.flatnonzero(row)
        if len(idx)>=2:
            rng.shuffle(idx)
            test[i,idx[:max(1,int(.2*len(idx)))]]=1
    return R-test,test


def recommend(d):
    R,W=matrix(d),RC.adjacency(d)
    runs=[]
    for seed in (42,11,23,37,59):
        tr,te=leave_out(R,seed)
        hybrid=RC.Hybrid().fit(tr,W)
        scores={"Popularity":RC.Popularity().fit(tr).score(tr),"ItemKNN":hybrid.knn.score(tr),
                "MF":RC.MF().fit(tr).score(tr),"SocialMF":hybrid.social.score(tr),"Hybrid":hybrid.score(tr)}
        if seed==42:
            scores["MF_original"]=original.MF(epochs=40).fit(tr).score(tr)
            scores["SocialMF_original"]=original.SocialMF(epochs=40).fit(tr,W).score(tr)
            scores["sign_only"]=RC.sign_only(tr,W)
            cold=[]
            for i in np.where(tr.sum(1)<3)[0]:
                cold.append(dict(uid=d["users"][i]["user_id"],train=int(tr[i].sum()),test=int(te[i].sum()),
                    friends=int((W[i]>0).sum()),
                    hits={name:int(te[i,RC.candidates(tr[i],S[i],10)].sum()) for name,S in scores.items()}))
            dump("cold",cold)
        runs.append(dict(split=seed,n_test=int(te.sum()),scores={name:RC.evaluate(tr,te,S) for name,S in scores.items()}))
    avg={k:float(np.mean([r["scores"][k]["cold_p@10"] for r in runs])) for k in runs[-1]["scores"]}
    dump("recommend",dict(model_seed=42,epochs=40,mean_cold=avg,runs=runs))


def moderation(d):
    old,cli=OldClient(backend="mock"),llm_client.LLMClient(backend="mock")
    rows=d["texts"][:200]
    results=[]
    for row in rows:
        t=row["text"]
        results.append(dict(**row,before=old.moderate(t),after=cli.moderate(t)))
    def summary(key):
        a=[r[key] for r in results]
        risks=[(r,t) for r,t in zip(a,rows) if r["label"]!="normal"]
        return dict(**metrics([r["label"] for r in rows],[r["label"] for r in a]),
                    trace=sum(bool(r["evidence"]) and r["evidence"] in t["text"] for r,t in zip(a,rows)),
                    risks=len(risks),risk_trace=sum(bool(r["evidence"]) and r["evidence"] in t["text"] for r,t in risks),
                    triggers=sum(bool(llm_client.RULES[r["label"]].search(r["evidence"])) for r,t in risks))
    dump("llm",dict(n=len(rows),backend="mock",before=summary("before"),after=summary("after")))
    dump("audit_samples",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    jobs=dict(data=describe,supervised=supervised,cluster=clustering,recommend=recommend,llm=moderation)
    for job in [*jobs,"all"]:
        parser.add_argument("--"+job,action="store_true")
    args=parser.parse_args()
    data=D.load_all(ROOT/"data")
    for key,fn in jobs.items():
        if args.all or getattr(args,key):
            fn(data)
    if not any(vars(args).values()):
        parser.print_help()
