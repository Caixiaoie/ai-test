"""启动本机演示，可用 --mock 强制离线规则，--no-browser 仅启动服务。"""
from pathlib import Path
import argparse
import importlib.util
import os
import sys
import threading
import time
import webbrowser
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def show_when_ready(url):
    for _ in range(100):
        try:
            with urlopen(url+"api/stats",timeout=.5) as response:
                if response.status==200:
                    webbrowser.open(url)
                    return
        except OSError:
            time.sleep(.2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--port",type=int,default=8000)
    parser.add_argument("--mock",action="store_true")
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    os.chdir(ROOT)
    from scripts.get_model import DEST, NAME
    enabled=(not args.mock and (DEST/NAME).is_file()
             and importlib.util.find_spec("llama_cpp") is not None)
    os.environ["LLM_BACKEND"]="gguf" if enabled else "mock"
    from app.main import app
    import uvicorn
    url=f"http://127.0.0.1:{args.port}/"
    print("本地 Qwen 与规则联合审核" if enabled else "离线规则审核", url, flush=True)
    if not args.no_browser:
        threading.Thread(target=show_when_ready,args=(url,),daemon=True).start()
    uvicorn.run(app,host="127.0.0.1",port=args.port,log_level="info")
