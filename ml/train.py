"""Run from the project root. Offline by default."""
from pathlib import Path
import sys
import os
import argparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

from ml import quality, supervised, cluster, curves, comparison, robustness, audit_eval
from scripts.baseline import reproduce


def main():
    parser = argparse.ArgumentParser()
    for key in ("all", "baseline", "supervised", "cluster", "recommend", "llm"):
        parser.add_argument("--" + key, action="store_true")
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.error("请选择 --all 或一个实验模块")
    if args.all or args.baseline:
        reproduce()
    quality.inspect()
    if args.all or args.supervised:
        grid, chosen = supervised.run()
        curves.draw(grid, chosen, "loss", "LR loss    " +
                    "    ".join(f"{key} = {chosen[key]}" for key in ("lr", "l2", "epochs")))
    if args.all or args.cluster:
        grid, chosen = cluster.run()
        curves.draw(grid, chosen, "sse", f'K-Means SSE    k = {chosen["k"]}    seed = {chosen["seed"]}')
    if args.all or args.recommend:
        comparison.run()
        robustness.run()
    if args.all or args.llm:
        audit_eval.run()


if __name__ == "__main__":
    main()
