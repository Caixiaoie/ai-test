import json
import unittest
from unittest.mock import Mock
import numpy as np
from app.service import Service
from ml.llm_client import LLMClient
from ml.recommend import laplacian_gradient
from ml.supervised import LogisticRegression
from ml.train import leave_out


class Audit(unittest.TestCase):
    text="今天在图书馆自习到下午，看到有人招募刷单返利"
    def run_mock(self, *replies):
        c=LLMClient(backend="local")
        c.chat=Mock(side_effect=replies)
        return c.moderate(self.text)

    def test_retry(self):
        result=self.run_mock("bad",json.dumps(dict(label="ad",confidence=.5,evidence="刷单")))
        self.assertEqual((result["attempts"],result["source"]),(2,"local"))

    def test_schema(self):
        invalid=[json.dumps(dict(label=k,confidence=c,evidence=e)) for k,c,e in
                 [("fake",.7,"刷单"),("ad",True,"刷单"),("ad",.5,"图书馆")]]
        r=self.run_mock(*invalid)
        self.assertTrue(r["fallback"])
        self.assertEqual(r["label"],"ad")
        self.assertEqual(self.text[r["start"]:r["end"]],"刷单")

    def test_invalid(self):
        self.assertTrue(self.run_mock("[]","null",'{"label":"ad","confidence":0.9,"evidence":"编造"}')["fallback"])

    def test_timeout(self):
        r=self.run_mock(*[TimeoutError() for _ in range(3)])
        self.assertEqual((r["source"],r["attempts"],r["fallback"]),("mock",3,True))

    def test_unicode(self):
        text="📗借书后有人泄露手机号"
        a=LLMClient("mock").moderate(text)
        self.assertEqual(text[a["start"]:a["end"]],"手机号")


class Models(unittest.TestCase):
    def test_social_sign(self):
        p=np.array([[1.],[0.]])
        p-=.1*laplacian_gradient(np.array([[0,1],[1,0]]),p)
        self.assertLess(abs(p[0,0]-p[1,0]),1.)

    def test_mean_loss(self):
        X=np.eye(3)
        y=np.array([0,0,1])
        a=LogisticRegression(epochs=5).fit(X,y)
        b=LogisticRegression(epochs=5).fit(np.vstack([X,X]),np.tile(y,2))
        np.testing.assert_allclose(a.w_,b.w_)


class Platform(unittest.TestCase):
    def setUp(self):
        self.s=Service(client=LLMClient("mock"))
        self.addCleanup(self.s.conn.close)

    def test_split(self):
        a,b=leave_out(self.s.R,42)
        self.assertFalse(np.any(a*b))
        self.assertEqual((int(b.sum()),int((a.sum(1)<3).sum())),(970,20))

    def test_catalogue(self):
        s=self.s
        for uid,i in s.users.items():
            rows=s.recommend([uid],10)[0]
            for item in rows:
                self.assertTrue(item["reason"])
                self.assertEqual(s.R[i,int(item["item_id"][1:])-1],0)
                if "reference" in item["proof"]:
                    self.assertEqual(s.R[i,int(item["proof"]["reference"][1:])-1],1)

    def test_batch(self):
        ids=["u0301","u0312","u0001","u0301"]
        self.assertEqual(self.s.recommend(ids,5),[self.s.recommend([u],5,cache=False)[0] for u in ids])

    def test_publish(self):
        s=self.s
        s.recommend(["u0261"],5)
        self.assertFalse(s.publish("u0301","有人专业代写数学作业","课程资料")["published"])
        self.assertTrue(s.cache)
        s.publish("u0301","周五在图书馆读书","社团活动")
        self.assertFalse(s.cache)
        self.assertEqual(s.recommend(["u0261"],5)[0][0]["item_id"],"p2")
        self.assertFalse(s.records("u0261",5))
        self.assertEqual(len(s.records("u0301",5)),2)

    def test_bounds(self):
        with self.assertRaises(ValueError):
            self.s.recommend(["u0000"],5)
        with self.assertRaises(ValueError):
            self.s.recommend(["u0301"],21)
        with self.assertRaises(ValueError):
            self.s.publish("u0301","  ","课程资料")
