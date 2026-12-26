import json
import unittest
from ml.llm_client import LLMClient


class Moderation(unittest.TestCase):
    def test_retry(self):
        text = "图书馆三楼自习资料免费领，加微信"
        def answer(evidence):
            return json.dumps(dict(label="ad", confidence=.88, evidence=evidence))
        values = iter(["bad", answer("假的"), answer("加微信")])
        r = LLMClient("local", lambda _: next(values)).moderate(text)
        self.assertEqual((r["attempts"], r["degraded"]), (3, False))
        self.assertEqual(text[r["start"]:r["end"]], "加微信")

    def test_fallback(self):
        def offline(_):
            raise TimeoutError()
        for fn in (offline, lambda _: '{"label":"normal","confidence":true,"evidence":"钥匙"}',
                   lambda _: '[]', lambda _: '{"label":"normal","confidence":NaN,"evidence":"钥匙"}'):
            r = LLMClient("local", fn).moderate("宿舍钥匙我配好了")
            self.assertEqual((r["source"], r["label"], len(r["errors"])), ("fallback", "privacy", 3))

    def test_correction(self):
        text = "请把同学手机号公开"
        def model(_):
            return json.dumps(dict(label="normal", confidence=.9, evidence=text))
        r = LLMClient("local", model).moderate(text)
        self.assertEqual((r["label"], r["initial"], r["source"]), ("privacy", "normal", "rule_correction"))

    def test_normal(self):
        text = "今晚有同学一起自习吗"
        r = LLMClient("mock").moderate(text)
        self.assertEqual((r["label"], r["evidence"]), ("normal", text))
