"""Open the browser only after binding the loopback port."""
import os
import webbrowser
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.main import server


if __name__ == "__main__":
    try:
        httpd = server()
    except OSError:
        httpd = server(0)
    with httpd:
        url = f"http://127.0.0.1:{httpd.server_port}/"
        print(url, httpd.campus.llm.backend, flush=True)
        if not os.getenv("NO_BROWSER"):
            webbrowser.open(url)
        httpd.serve_forever()
