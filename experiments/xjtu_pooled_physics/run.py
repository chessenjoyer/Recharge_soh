"""Reproduce the pooled physics experiment from archived forecasts or upstream data."""

import argparse
from pathlib import Path
import subprocess
import sys

from experiments.xjtu_pooled_physics.paper_models import MODELS

PACKAGE = "experiments.xjtu_pooled_physics"
RESULTS = Path(__file__).parent / "results"


def run(name, *args):
    subprocess.run([sys.executable, "-m", PACKAGE+"."+name, *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Train base models before replaying the ensemble")
    parser.add_argument("--artifacts", type=Path, help="Local copy of the upstream data and repositories")
    parser.add_argument("--pgkan-source", type=Path, help="Optional Zhao PGKAN checkout outside article_sources/pgkan")
    parser.add_argument("--results", type=Path, default=RESULTS, help="Directory for this experiment's outputs")
    args = parser.parse_args()
    if args.refit and args.artifacts is None:
        parser.error("--refit requires --artifacts")
    if args.refit:
        shared = ["--artifacts", args.artifacts, "--output", args.results]
        run("liu", *shared)
        run("liu", *shared, "--suite", "small", "--device", "cpu")
        for model in MODELS:
            custom = ["--source", args.pgkan_source] if model == "zhao_pgkan" and args.pgkan_source else []
            run("paper_models", *shared, "--model", model, *custom)
        for module in ("recharge_models", "pi_transformer", "filters"):
            run(module, *shared)
        run("peng_reference", *shared, "--include-satellite-history")
    run("blend", "--stage", "select", "--results", args.results)
    run("blend", "--stage", "score", "--results", args.results)
    run("paired_gain", "--results", args.results)
    if args.artifacts:
        run("audit", "--artifacts", args.artifacts, "--results", args.results)
    run("plot", "--comparison", args.results / "comparison.csv", "--output", args.results / "comparison.png")
    run("report", "--results", args.results, "--output", args.results.parent / "TABLES.md")


if __name__ == "__main__":
    main()
