"""Reproduce the XJTU development-fold tables, optionally refitting every candidate."""

import argparse
import subprocess
import sys
from pathlib import Path


def run(module, *args):
    command = [sys.executable, "-m", "experiments.xjtu_capacity." + module, *map(str, args)]
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Train all alternatives before scoring")
    parser.add_argument("--artifacts", type=Path, help="Local ReCharge data, upstream code and weights")
    parser.add_argument("--pgkan-source", type=Path, help="Optional separate upstream PGKAN checkout")
    parser.add_argument("--destination", type=Path, help="New experiment directory for a full refit")
    args = parser.parse_args()
    if args.refit and (args.artifacts is None or args.destination is None):
        parser.error("--refit requires --artifacts and --destination")
    directory = (args.destination or Path(__file__).parent).resolve()
    results = directory / "results"
    if args.refit:
        if directory.exists() and any(directory.iterdir()):
            parser.error("--destination must be empty for a new refit")
        results.mkdir(parents=True)
        artifacts = args.artifacts.resolve()
        scratch = directory / "scratch"
        common = ("--artifacts", artifacts)
        run("tabular", *common, "--output", results)
        run("sequence", *common, "--work", scratch / "sequence", "--output", results)
        pgkan = ("--pgkan-source", args.pgkan_source.resolve()) if args.pgkan_source else ()
        run("paper", "--all", *common, *pgkan, "--out", results)
        cache = scratch / "filters"
        for width_scale in (2, 4):
            run("filters_tab", "--stage", "fit", *common, "--cache", cache, "--width-scale", width_scale)
        for rows, estimators in ((4096, 2), (0, 2), (2048, 4)):
            run("filters_tab_context", *common, "--output", cache, "--rows", rows, "--estimators", estimators)
        run("filters_tab", "--stage", "join", "--cache", cache, "--output", results)
    run("evaluate", "--results", results)
    run("report", "--results", results)


if __name__ == "__main__":
    main()
