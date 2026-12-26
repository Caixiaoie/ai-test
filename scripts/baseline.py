"""Reproduce the teacher's experiments without overwriting the reference."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def reproduce():
    env = dict(os.environ, LLM_BACKEND="mock", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        env.pop(key, None)
    tmp = ROOT / ".local" / "original"
    tmp.mkdir(parents=True, exist_ok=True)
    for script, args in [("scripts/gen_data.py", []), ("ml/train.py", ["--all"])]:
        # The Windows embeddable distribution ignores the script directory in sys.path.
        entry = ("import runpy,sys,os; sys.argv=sys.argv[1:]; "
                 "sys.path.insert(0,os.path.dirname(sys.argv[0])); "
                 "runpy.run_path(sys.argv[0],run_name='__main__')")
        subprocess.run([sys.executable, "-c", entry, str(ROOT / "baseline" / script), *args],
                       cwd=tmp, env=env, check=True)
    out = ROOT / "reports" / "original"
    out.mkdir(parents=True, exist_ok=True)
    for path in (Path(tmp) / "reports").glob("*.json"):
        shutil.copyfile(path, out / path.name)


if __name__ == "__main__":
    reproduce()
