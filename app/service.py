"""单进程演示服务。发布写入、缓存失效与推荐快照使用同一把锁。"""
from collections import OrderedDict
from pathlib import Path
from threading import RLock
from time import perf_counter
import sqlite3
import json
import numpy as np
from ml import data as D, recommend as RC, llm_client

ROOT = Path(__file__).resolve().parents[1]
CLOCK = perf_counter


class Service:
    def __init__(self, db=":memory:", client=None):
        start = CLOCK()
        self.client = client or llm_client.LLMClient()
        self.lock = RLock()
        self.conn = sqlite3.connect(str(db), check_same_thread=False)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS audit
            (id INTEGER PRIMARY KEY, uid TEXT, body TEXT, category TEXT, result TEXT,
             published INTEGER, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
        self.conn.execute("CREATE INDEX IF NOT EXISTS user_records ON audit(uid,id)")
        self.data = d = D.load_all(ROOT/"data")
        self.users = {r["user_id"]: i for i,r in enumerate(d["users"])}
        self.items = d["items"]
        self.categories = sorted({x["category"] for x in self.items})
        self.R = D.build_matrix(d["inter"],len(self.users),len(self.items))
        self.model = RC.Hybrid().fit(self.R,RC.adjacency(d))
        self.cache = OrderedDict()
        self.hot = 0
        self.posts = self.conn.execute(
            "SELECT id,uid,body,category FROM audit WHERE published=1 ORDER BY id DESC LIMIT 20").fetchall()
        self.warm = CLOCK()-start

    def publish(self, uid, text, category):
        if uid not in self.users or category not in self.categories or not 4 <= len(text.strip()) <= 500 or len(text)>500:
            raise ValueError("请检查账号、分类，并输入 4 至 500 字")
        audit = self.client.moderate(text)
        ok = audit["label"] == "normal"
        with self.lock:
            with self.conn:
                cur = self.conn.execute("INSERT INTO audit(uid,body,category,result,published) VALUES(?,?,?,?,?)",
                                        (uid,text,category,json.dumps(audit,ensure_ascii=False),int(ok)))
            if ok:
                self.posts = [(cur.lastrowid,uid,text,category),*self.posts[:19]]
                self.cache.clear()
            return dict(id=cur.lastrowid, audit=audit, published=ok)

    def records(self, uid, limit):
        with self.lock:
            rows = self.conn.execute("""SELECT id,body,category,result,published,created FROM audit
                WHERE uid=? ORDER BY id DESC LIMIT ?""",(uid,limit)).fetchall()
            return [dict(id=i,text=t,category=c,published=bool(p),utc=ts,**json.loads(a))
                    for i,t,c,a,p,ts in rows]

    def explain(self, i, j, score, knn, social):
        model, R = self.model,self.R
        meta = dict(known=int(R[i].sum()), item_id=self.items[j]["item_id"])
        if model.isolated[i]:
            reason = f"暂无行为和好友，按热度推荐。已有 {int(model.pop[j])} 人互动。"
            meta.update(method="Popularity",users=int(model.pop[j]))
        elif model.cold[i]:
            count = int(((model.W[i]>0) & (R[:,j]>0)).sum())
            reason = f"历史互动 {meta['known']} 条，{count} 位好友看过。近邻与社交分解按 55% 和 45% 融合。"
            meta.update(method="Hybrid",friends=count,knn=round(float(knn),6),social=round(float(social),6))
        else:
            contrib = R[i] * model.knn.S_[:,j]
            h = int(np.argmax(contrib))
            if contrib[h] > 0:
                ref = self.items[h]["item_id"]
                co = int(R[:,h] @ R[:,j])
                reason = f"你看过 {ref}，有 {co} 人也看过这两条内容。余弦相似度 {contrib[h]:.3f}。"
                meta.update(method="ItemKNN",reference=ref,common=co,cosine=float(contrib[h]))
            else:
                reason = "近邻得分为零，按未读候选的并列顺序补齐。"
                meta.update(method="tie")
        return dict(**self.items[j],score=round(float(score),5),reason=reason,proof=meta)

    def recommend(self, uids, k, *, cache=True, reference=False, stats=None):
        if not 1 <= k <= 20 or not 1 <= len(uids) <= 32 or any(uid not in self.users for uid in uids):
            raise ValueError("用户或推荐数量无效")
        t = CLOCK()
        with self.lock:
            out, miss = {}, []
            now = CLOCK()
            for uid in dict.fromkeys(uids):
                key = uid,k
                pair = self.cache.get(key) if cache else None
                if pair and now < pair[0]:
                    out[uid] = pair[1]
                    self.cache.move_to_end(key)
                    self.hot += 1
                else:
                    miss.append(uid)
            lookup = CLOCK()
            ids = [self.users[u] for u in miss]
            if ids:
                if reference:
                    # 相同业务规则的慢路径，逐用户重算全量分数，禁止缓存。
                    full = []
                    for i in ids:
                        from baseline.ml.recommend import ItemKNN
                        old = ItemKNN()
                        old.S_ = self.raw_similarity
                        K = old.score(self.R)
                        M = self.model.social.score(self.R)
                        S = .55*RC.scale(K)+.45*RC.scale(M) if self.model.cold[i] else K
                        if self.model.isolated[i]:
                            S[i] = self.model.pop
                        full.append((S[i],K[i],M[i]))
                    scores, knn, social = map(np.stack,zip(*full))
                else:
                    scores,knn,social = self.model.batch(ids)
            scored = CLOCK()
            picks = [RC.candidates(self.R[i],scores[b],k) for b,i in enumerate(ids)]
            ranked = CLOCK()
            for b,(i,uid) in enumerate(zip(ids,miss)):
                rows = []
                for pid,owner,text,category in self.posts:
                    if owner != uid:
                        rows.append(dict(item_id=f"p{pid}",title=text,category=category,owner_id=owner,score=None,
                            reason=f"新帖探索位。{owner} 发布的最新过审内容，审核编号 {pid}。",
                            proof=dict(method="recent",audit_id=pid)))
                        break
                for j in picks[b][:k-len(rows)]:
                    rows.append(self.explain(i,int(j),scores[b,j],knn[b,j],social[b,j]))
                out[uid] = rows
                if cache:
                    self.cache[uid,k] = (CLOCK()+60,rows)
                    self.cache.move_to_end((uid,k))
                    if len(self.cache)>512:
                        self.cache.popitem(last=False)
            result = [out[u] for u in uids]
            end = CLOCK()
        if stats is not None:
            stats.update(lookup=lookup-t,score=scored-lookup,rank=ranked-scored,explain=end-ranked,
                         hits=len(out)-len(miss))
        return result

