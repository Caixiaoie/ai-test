"""Offline campus demo. No CDN or server framework is required."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, parse_qs
from time import perf_counter
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from app.service import Campus

ASSETS = {"/catalog.json": ("catalog.json", "application/json"),
          "/": ("index.html", "text/html"), "/ui.js": ("ui.js", "text/javascript"),
          "/style.css": ("style.css", "text/css"), "/campus.svg": ("campus.svg", "image/svg+xml")}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def respond(self, body, status=200, mime="application/json", timing=None):
        t = perf_counter()
        if isinstance(body, bytes):
            data = body
        else:
            data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; frame-ancestors 'none'")
        if timing is not None:
            timing["encode"] = (perf_counter()-t)*1000
            self.send_header("X-Timing", json.dumps(timing))
        self.end_headers()
        self.wfile.write(data)

    def dispatch(self):
        url = urlsplit(self.path)
        path = url.path
        api = self.server.campus
        if self.command == "GET":
            if path in ASSETS:
                file, mime = ASSETS[path]
                return self.respond((ROOT / "app/static" / file).read_bytes(), mime=mime)
            q = parse_qs(url.query)
            uid = q.get("user_id", [""])[0]
            if path == "/api/recommend":
                records, times = api.recommend([uid], int(q.get("k", [10])[0]), self.server.mode)
                return self.respond(records[0], timing=times)
            if path == "/api/audit":
                return self.respond(api.audit(uid))
            if path == "/api/stats":
                return self.respond(dict(users=len(api.users), items=len(api.items),
                                         interactions=int(api.model.R.sum()), backend=api.llm.backend))
        else:
            size = int(self.headers.get("Content-Length", 0))
            if not 1 <= size <= 16384 or self.headers.get_content_type() != "application/json":
                self.close_connection = True
                raise ValueError("需要长度合规的 JSON 请求")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("需要 JSON 对象")
            uid = data.get("user_id")
            if path == "/api/login":
                return self.respond(api.login(uid))
            if path == "/api/publish":
                return self.respond(api.publish(uid, data.get("text")))
            if path == "/api/recommend/batch":
                records, times = api.recommend(data.get("user_ids"), data.get("k", 10), self.server.mode)
                return self.respond(records, timing=times)
        self.respond({"error": "未找到接口"}, 404)

    def do_GET(self):
        try:
            self.dispatch()
        except (ValueError, TypeError) as exc:
            self.respond({"error": str(exc)[:120]}, 400)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception:
            self.respond({"error": "服务暂时不可用"}, 500)

    do_POST = do_GET


def server(port=8000, mode="cached", campus=None):
    host = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    host.campus, host.mode = campus or Campus(), mode
    return host


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with server(args.port) as httpd:
        print(f"松间社群 http://127.0.0.1:{args.port}  /  {httpd.campus.llm.backend}", flush=True)
        httpd.serve_forever()
