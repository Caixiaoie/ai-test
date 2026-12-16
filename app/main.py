"""启动后访问 http://127.0.0.1:8000。课程模拟登录，仅绑定本机。"""
from pathlib import Path
import os
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ["OPENBLAS_NUM_THREADS"]="1"
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from app.service import Service

app=FastAPI(title="校园社群推荐与审核",docs_url=None,redoc_url=None)
service=Service(os.getenv("CAMPUS_DB",str(ROOT/"campus.sqlite")))
app.mount("/static",StaticFiles(directory=ROOT/"app/static"),name="static")


class Login(BaseModel):
    user_id:str


class Post(BaseModel):
    text:str
    category:str="社团活动"
    user_id:str|None=None


class Batch(BaseModel):
    user_ids:list[str]=Field(min_length=1,max_length=32)
    k:int=Field(default=10,ge=1,le=20)


def user(uid):
    if uid not in service.users:
        raise HTTPException(404,"未找到该用户，请使用 u0001 至 u0320")
    return uid


@app.get("/")
def index():
    return FileResponse(ROOT/"app/static/index.html")


@app.post("/api/login")
def login(body:Login,response:Response):
    uid=user(body.user_id)
    response.set_cookie("campus_demo",uid,httponly=True,samesite="strict")
    i=service.users[uid]
    return dict(user_id=uid,name=service.data["users"][i]["dept"],known=int(service.R[i].sum()))


@app.post("/api/publish")
def publish(body:Post,request:Request):
    uid=user(body.user_id or request.cookies.get("campus_demo"))
    try:
        return service.publish(uid,body.text,body.category)
    except ValueError as e:
        raise HTTPException(400,str(e)) from e


@app.get("/api/recommend")
def recommend(user_id:str,k:int=Query(10,ge=1,le=20)):
    return service.recommend([user(user_id)],k)[0]


@app.post("/api/recommend/batch")
def batch(body:Batch):
    return service.recommend([user(u) for u in body.user_ids],body.k)


@app.get("/api/audit")
def audit(request:Request,user_id:str|None=None,limit:int=Query(20,ge=1,le=100)):
    return service.records(user(user_id or request.cookies.get("campus_demo")),limit)


@app.get("/api/stats")
def stats():
    return dict(users=len(service.users),items=len(service.items),interactions=len(service.data["inter"]),
                llm_backend=service.client.backend,llm_model=service.client.model,categories=service.categories,
                warm_sec=round(service.warm,4),cache_size=len(service.cache),hits=service.hot)


if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="127.0.0.1",port=int(os.getenv("PORT","8000")))
