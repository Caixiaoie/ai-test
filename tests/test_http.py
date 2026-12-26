from http.client import HTTPConnection
import json
import threading
import unittest

from app.main import server
from app.service import Campus
from ml.llm_client import LLMClient


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host = server(0, campus=Campus(LLMClient("mock")))
        cls.thread = threading.Thread(target=cls.host.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.host.shutdown()
        cls.thread.join()
        cls.host.server_close()

    def request(self, path, body=None, expected=200):
        client = HTTPConnection(*self.host.server_address, timeout=5)
        try:
            data = None if body is None else json.dumps(body).encode()
            client.request("GET" if data is None else "POST", path, data, {"Content-Type": "application/json"})
            res = client.getresponse()
            self.assertEqual(res.status, expected)
            self.assertEqual(res.getheader("X-Content-Type-Options"), "nosniff")
            return json.loads(res.read())
        finally:
            client.close()

    def test_invalid(self):
        self.request("/api/login", [], 400)
        self.request("/api/recommend?user_id=u0101&k=0", expected=400)
        self.request("/api/not-found", expected=404)
        self.request("/api/recommend/batch", {"user_ids": ["u0101"]*65}, 400)

    def test_parity(self):
        single = self.request("/api/recommend?user_id=u0101&k=3")
        group = self.request("/api/recommend/batch", {"user_ids": ["u0101", "u0101"], "k": 3})
        self.assertEqual(group, [single, single])

    def test_text_as_data(self):
        body = dict(user_id="u0101", text="📚 <b>图书馆自习</b>，加微信")
        record = self.request("/api/publish", body)
        self.assertFalse(record["published"])
        a = record["audit"]
        self.assertEqual(body["text"][a["start"]:a["end"]], "加微信")
        self.assertEqual(self.request("/api/audit?user_id=u0101")[0], record)
