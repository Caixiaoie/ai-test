#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
python scripts/gen_data.py --seed 20260101
python scripts/baseline.py --all
python ml/train.py --all
python -m unittest discover -s tests -v
python scripts/benchmark.py
echo "已完成实验，运行 python run_demo.py 启动应用。"
