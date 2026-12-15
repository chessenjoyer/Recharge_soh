"""Run SoH experiments using local copies of the authors' repositories."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.stages import commands
from soh.constants import PROJECT_ROOT


AUTHOR_STAGES = ("liu", "wang", "pgkan")


def select_stages(jobs, steps=None, start_at=None):
    """Expand author names to CPU and CUDA stages in manifest order."""

    def resolve(name):
        if name in jobs:
            return [name]
        if name in AUTHOR_STAGES:
            matches = [key for key in jobs if key in (f"{name}_cpu", f"{name}_cuda")]
            if matches:
                return matches
        raise ValueError(f"Unknown stage {name!r}. Available stages: {', '.join(jobs)}")

    selected = list(jobs) if steps is None else [key for step in steps for key in resolve(step)]
    if len(set(selected)) != len(selected):
        raise ValueError("A stage was requested more than once")
    if start_at is not None:
        selected = selected[selected.index(resolve(start_at)[0]):]
    return selected


def execute(jobs, selected, output, list_only=False):
    env = os.environ.copy()
    env.setdefault("SKB_DATA_DIRECTORY", str(output / "cache" / "skrub"))
    paths = [str(PROJECT_ROOT), str(PROJECT_ROOT / "Model"), env.get("PYTHONPATH")]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, paths))

    def command_for(name):
        return [sys.executable, "-m", *map(str, jobs[name])]

    if "supervisor" in selected and selected[0] != "supervisor" and not list_only:
        subprocess.run([*command_for("supervisor"), "--check-inputs"], env=env, cwd=PROJECT_ROOT, check=True)
    for name in selected:
        command = command_for(name)
        if list_only:
            print(name, json.dumps(command, ensure_ascii=False))
            continue
        output.mkdir(parents=True, exist_ok=True)
        log = output / f"{name}.log"
        if log.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            log = output / f"{name}.{stamp}.log"
        print(f"{name} -> {log}", flush=True)
        with log.open("x", encoding="utf-8") as stream:
            subprocess.run(command, env=env, cwd=PROJECT_ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=PROJECT_ROOT, help="Directory containing artifacts/article_sources")
    parser.add_argument("--output", type=Path, required=True, help="Working directory for new fits and their logs")
    parser.add_argument("--pgkan-source", type=Path, help="PGKAN checkout if outside artifacts/article_sources/pgkan")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--author-device", choices=["release", "cpu", "cuda"], default="release",
                        help="Use each model's recorded device (release) or force CPU or CUDA for all models")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--start-at", help="Resume at this stage in the same output directory")
    stages.add_argument("--steps", nargs="+", help="Run specific steps in the given order")
    parser.add_argument("--resume-peng", action="store_true", help="Continue the Peng HPO stage using its stored protocol")
    parser.add_argument("--list", action="store_true", help="Print the resolved commands without fitting")
    args = parser.parse_args(argv)
    workspace, output = args.workspace.resolve(), args.output.resolve()
    pgkan = args.pgkan_source.resolve() if args.pgkan_source else workspace / "artifacts/article_sources/pgkan"
    training_keys = {name + suffix for name in AUTHOR_STAGES for suffix in ("", "_cpu", "_cuda")}
    include_authors = not args.steps or bool(training_keys.intersection(args.steps))
    jobs = commands(workspace, output, args.device, pgkan, args.author_device, include_authors)
    if args.resume_peng:
        jobs["peng"].append("--resume")
    try:
        selected = select_stages(jobs, steps=args.steps, start_at=args.start_at)
    except ValueError as exc:
        parser.error(str(exc))
    execute(jobs, selected, output, list_only=args.list)


if __name__ == "__main__":
    main()
