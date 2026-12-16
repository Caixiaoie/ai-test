"""在本机环回接口计时。提供等价输出，测量每次请求的实际耗时而非平均吞吐推算。"""
import sys
import os
from pathlib import Path
from time import perf_counter, sleep
import csv
import socket
import threading
from http.client import HTTPConnection
import json
import platform

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from app.service import Service
from baseline.ml.recommend import ItemKNN

bench=FastAPI()
s=Service()
s.raw_similarity=ItemKNN().fit(s.R).S_


@bench.post("/measure")
def measure(body:dict):
    mode=body["mode"]
    row={}
    result=s.recommend(body["uids"],10,cache=mode=="warm",reference=mode=="before",stats=row)
    start=perf_counter()
    response=JSONResponse(result)
    row["encode"]=perf_counter()-start
    response.headers["X-Trace"]=json.dumps(row)
    return response


def main():
    rng=np.random.default_rng(42)
    sock=socket.socket()
    sock.bind(("127.0.0.1",0))
    port=sock.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(bench,log_level="error",access_log=False))
    thread=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:
            break
        sleep(.025)
    http=HTTPConnection("127.0.0.1",port,timeout=12)
    def request(uids,mode):
        data=json.dumps(dict(mode=mode,uids=uids))
        t=perf_counter()
        http.request("POST","/measure",data,{"Content-Type":"application/json"})
        r=http.getresponse()
        payload=r.read()
        elapsed=perf_counter()-t
        assert r.status==200, payload
        stages=json.loads(r.getheader("X-Trace"))
        hits=stages.pop("hits")
        stages["other"]=elapsed-sum(stages.values())
        stages["total"]=elapsed
        return [[x["item_id"] for x in row] for row in json.loads(payload)],dict(
            mode=mode,size=len(uids),hits=hits,**{k:round(v*1000,6) for k,v in stages.items()})
    rows=[]
    for size in (1,8):
        for iteration in range(-10,120):
            uids=[str(x) for x in rng.choice(list(s.users),size,replace=False)]
            # 预热本次键，另外两条路径强制绕过缓存。
            expected,_=request(uids,"warm")
            for mode in rng.permutation(["before","cold","warm"]):
                actual,row=request(uids,str(mode))
                assert actual==expected,(uids,actual,expected)
                if iteration>=0:
                    rows.append(dict(iteration=iteration,**row))
    http.close()
    server.should_exit=True
    thread.join(timeout=3)
    out=ROOT/"reports"
    with (out/"timings.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    summary=[]
    for size in (1,8):
        for mode in ("before","cold","warm"):
            group=[row for row in rows if row["size"]==size and row["mode"]==mode]
            p95={key:round(float(np.percentile([r[key] for r in group],95)),5)
                 for key in ("lookup","score","rank","explain","encode","other","total")}
            summary.append(dict(size=size,mode=mode,n=len(group),hits=sum(r["hits"] for r in group),**p95))
    result=dict(seed=42,os=platform.system(),python=platform.python_version(),numpy=np.__version__,
                protocol="HTTP/1.1 loopback, keep-alive, serial, k=10",p95_ms=summary)
    (out/"benchmark.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(*summary,sep="\n")


if __name__=="__main__":
    main()
