"""Reproduce the teacher's experiments without overwriting the reference."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def reproduce():
    env = dict(os.environ, LLM_BACKEND="mock", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for script, args in [("scripts/gen_data.py", []), ("ml/train.py", ["--all"])]:
            subprocess.run([sys.executable, str(ROOT / "baseline" / script), *args],
                           cwd=tmp, env=env, check=True)
        out = ROOT / "reports" / "original"
        out.mkdir(parents=True, exist_ok=True)
        for path in (Path(tmp) / "reports").glob("*.json"):
            shutil.copyfile(path, out / path.name)


if __name__ == "__main__":
    reproduce()
