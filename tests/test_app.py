import unittest
from app.cache import Cache
from app.service import Campus
from ml.llm_client import LLMClient


class Service(unittest.TestCase):
    def setUp(self):
        self.s = Campus(LLMClient("mock"))

    def test_ttl_and_limit(self):
        clock = [1]
        c = Cache(2, 10, lambda: clock[0])
        for i in range(3):
            c.put(i, i)
        self.assertIsNone(c.get(0))
        self.assertEqual(c.get(1), 1)
        clock[0] = 11
        self.assertIsNone(c.get(1))

    def test_closed_loop(self):
        a, b = "u0101", "u0202"
        self.s.recommend([b])
        x = self.s.publish(a, "刷单返利加微信")
        self.assertFalse(x["published"])
        self.assertEqual(self.s.recommend([b])[1]["misses"], 0)
        self.assertTrue(self.s.publish(a, "有人一起去图书馆吗")["published"])
        items, stats = self.s.recommend([b, a, b])
        self.assertEqual(stats["misses"], 2)
        self.assertEqual(items[0], items[2])
        self.assertEqual(items[0][0]["item_id"], "p0002")
        self.assertTrue(all(x["owner_id"] != a for x in items[1]))
        self.assertEqual(self.s.audit(b), [])
        self.assertEqual(len(self.s.audit(a)), 2)

    def test_errors(self):
        for users, k in [([], 1), (["u0000"], 1), (["u0101"], 0), (["u0101"], True)]:
            with self.assertRaises(ValueError):
                self.s.recommend(users, k)
        with self.assertRaises(ValueError):
            self.s.publish("u0101", "嘿")

    def test_empty(self):
        self.assertEqual(self.s.recommend(["u0001"])[0][0], [])
