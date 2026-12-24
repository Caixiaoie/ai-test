"""独立运行原工程。输入固定为教师数据，输出隔离到 baseline/reports。"""
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ["LLM_BACKEND"]="mock"
for key in ["LLM_MODEL","LLM_BASE_URL","LLM_API_KEY"]:
    os.environ.pop(key,None)
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/"baseline/ml"))
import train
train.REPORT_DIR="baseline/reports"
if __name__=="__main__":
    if len(sys.argv)==1:
        sys.argv.append("--all")
    train.main()
