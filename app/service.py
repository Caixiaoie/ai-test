import threading
from time import perf_counter
from collections import deque
import numpy as np
from app.cache import Cache
from app.explain import explain
from ml.data import read, matrices
from ml.recommend import Hybrid
from ml.ranking import top
from ml.llm_client import LLMClient


class Campus:
    def __init__(self, client=None):
        self.users, self.items = read("users"), read("items")
        self.index = {x["user_id"]: i for i, x in enumerate(self.users)}
        self.model = Hybrid(*matrices())
        self.llm = client or LLMClient()
        self.cache = Cache()
        self.posts = deque(maxlen=200)
        self.records = deque(maxlen=1000)
        self.lock = threading.RLock()
        self.sequence = 0

    def login(self, uid):
        if not isinstance(uid, str) or uid not in self.index:
            raise ValueError("请填写 u0001 至 u0320 之间的账号")
        i = self.index[uid]
        return dict(self.users[i], count=int(self.model.R[i].sum()), backend=self.llm.backend)

    def publish(self, uid, text):
        self.login(uid)
        if not isinstance(text, str) or not 4 <= len(text.strip()) <= 500:
            raise ValueError("正文需包含 4 至 500 个字符")
        text = text.strip()
        audit = self.llm.moderate(text)
        with self.lock:
            self.sequence += 1
            record = dict(id=self.sequence, user_id=uid, text=text, audit=audit,
                          published=audit["label"] == "normal")
            self.records.appendleft(record)
            if record["published"]:
                self.posts.appendleft(dict(item_id=f"p{self.sequence:04d}", title=text, owner_id=uid,
                                           category="校园新帖", score=None, proof={"audit_id": self.sequence},
                                           reason=f"最新通过审核的公开内容，审核编号 {self.sequence}。"))
                self.cache.clear()
            return record

    def audit(self, uid):
        self.login(uid)
        with self.lock:
            return [x for x in self.records if x["user_id"] == uid][:50]

    def _render(self, i, k, scores):
        uid = self.users[i]["user_id"]
        new = [x for x in self.posts if x["owner_id"] != uid][:min(2, k)]
        skip = [bool(seen) or item["owner_id"] == uid
                for seen, item in zip(self.model.R[i], self.items)]
        ids = top(sum(scores), skip, k-len(new))
        return new + [explain(self.model, i, j, scores, self.items) for j in ids]

    def recommend(self, uids, k=10, mode="cached"):
        start = perf_counter()
        if not isinstance(uids, list) or not 1 <= len(uids) <= 64:
            raise ValueError("每批需包含 1 至 64 个账号")
        if type(k) is not int or not 1 <= k <= 20:
            raise ValueError("k 需在 1 至 20 之间")
        for uid in uids:
            self.login(uid)
        with self.lock:
            values = {}
            todo = []
            for uid in dict.fromkeys(uids):
                found = self.cache.get((uid, k)) if mode == "cached" else None
                if found is None:
                    todo.append(self.index[uid])
                else:
                    values[uid] = found
            lookup = perf_counter()
            if todo:
                ids = np.arange(len(self.users)) if mode == "full" else todo
                arrays = self.model.components(ids)
            scored = perf_counter()
            for pos, i in enumerate(todo):
                uid = self.users[i]["user_id"]
                row = [a[i if mode == "full" else pos] for a in arrays]
                values[uid] = self._render(i, k, row)
                if mode == "cached":
                    self.cache.put((uid, k), values[uid])
            result = [values[uid] for uid in uids]
            end = perf_counter()
            return result, dict(lookup=(lookup-start)*1000, score=(scored-lookup)*1000,
                                rank_explain=(end-scored)*1000, misses=len(todo))
