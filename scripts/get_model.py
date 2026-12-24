"""可选的联网准备步骤。固定 Qwen 官方权重版本，验证完整性后移动到 models。"""
from pathlib import Path
import hashlib
from urllib.request import urlopen
import sys

REVISION = "9217f5db79a29953eb74d5343926648285ec7e67"
BASE = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/" + REVISION + "/"
NAME = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
DIGEST = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
DEST = Path(__file__).resolve().parents[1]/"models"


def fetch(folder):
    folder.mkdir(exist_ok=True, parents=True)
    model = folder/NAME
    if model.exists():
        with model.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() == DIGEST:
                print("校验通过", model)
                return
        raise ValueError("已有同名文件但校验不同，请先备份并移走该文件")
    with urlopen(BASE+"LICENSE",timeout=40) as r:
        (folder/"Qwen-LICENSE.txt").write_bytes(r.read())
    part = model.with_suffix(".part")
    digest = hashlib.sha256()
    with urlopen(BASE+NAME,timeout=100) as r, part.open("wb") as f:
        while data := r.read(2**20):
            digest.update(data)
            f.write(data)
    if digest.hexdigest()!=DIGEST:
        raise ValueError("模型文件不完整或校验值不同")
    part.replace(model)
    print("校验通过",model)


if __name__=="__main__":
    fetch(Path(sys.argv[1]) if len(sys.argv)>1 else DEST)
