"""Prepare pinned paper sources for Liu and the XJTU experiments."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from soh.constants import (
    LIU_COMMIT as COMMIT,
    PREPARE_SOURCES_SOURCE_PATHS as SOURCE_PATHS,
    PREPARE_SOURCES_UPSTREAM_URL as UPSTREAM_URL,
    WANG_DATA_COMMIT,
    XJTU_PENG2026_COMMIT,
)


def prepare_liu():
    from recharge_baseline.pikan_sources import save_sources

    checkout = Path("artifacts/article_sources/upstream_pikan")
    if not checkout.exists():
        checkout.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="pikan-", dir=checkout.parent, ignore_cleanup_errors=True) as stage:
            prepared = Path(stage) / "checkout"
            subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", UPSTREAM_URL, str(prepared)], check=True)
            git = ["git", "-C", str(prepared)]
            subprocess.run([*git, "sparse-checkout", "set", *SOURCE_PATHS], check=True)
            subprocess.run([*git, "checkout", "--detach", COMMIT], check=True)
            prepared.rename(checkout)
    actual = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise ValueError(f"Expected {COMMIT}, found {actual} in {checkout}")

    def read_blob(name, _url):
        return subprocess.check_output(["git", "-C", str(checkout), "show", f"{COMMIT}:{name}"])

    save_sources(read_blob)


def sparse_source(destination, url, commit, paths):
    """Reuse the checkout if the requested files match the pinned commit."""
    def validate(directory):
        git = ["git", "--no-optional-locks", "-C", str(directory)]
        head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        if head != commit:
            raise ValueError(f"{directory}: expected {commit}, found {head}")
        files = subprocess.check_output([*git, "ls-tree", "-r", "--name-only", commit, "--", *paths],
                                        text=True).splitlines()
        for path in paths:
            if not any(name == path or name.startswith(path + "/") for name in files):
                raise ValueError(f"{directory}: required path missing at {commit}: {path}")
        if subprocess.run([*git, "diff", "--quiet", commit, "--", *paths]).returncode != 0:
            if any(not (directory / name).exists() for name in files):
                raise ValueError(f"{directory}: required files are missing or modified")
            raise ValueError(f"{directory}: required files differ from {commit}")
        missing = [name for name in files if not (directory / name).is_file()]
        if missing:
            # Expand sparse checkouts only for files Git marked as skipped.
            entries = subprocess.check_output([*git, "ls-files", "-t", "--", *missing], text=True)
            skipped = {line[2:] for line in entries.splitlines() if line.startswith("S ")}
            if set(missing) != skipped:
                raise ValueError(f"{directory}: required files are missing")
            subprocess.run([*git, "sparse-checkout", "add", "--", *["/" + p for p in missing]],
                           check=True)
            if any(not (directory / name).is_file() for name in missing):
                raise ValueError(f"{directory}: could not expand the sparse checkout")

    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="xjtu-", dir=destination.parent, ignore_cleanup_errors=True) as stage:
            checkout = Path(stage) / "checkout"
            subprocess.run(["git", "init", "--quiet", str(checkout)], check=True)
            git = ["git", "-C", str(checkout)]
            for arguments in [
                ["remote", "add", "origin", url],
                ["config", "remote.origin.promisor", "true"],
                ["config", "remote.origin.partialclonefilter", "blob:none"],
                ["fetch", "--quiet", "--depth=1", "--no-tags", "--filter=blob:none", "origin", commit],
                ["sparse-checkout", "set", "--no-cone", "--", *["/" + path for path in paths]],
                ["checkout", "--quiet", "--detach", commit],
            ]:
                subprocess.run([*git, *arguments], check=True)
            validate(checkout)
            try:
                checkout.rename(destination)
                return
            except OSError:
                if not destination.exists():
                    raise
    validate(destination)


def prepare_xjtu(artifacts):
    sources = artifacts / "article_sources"
    sparse_source(sources / "wang_pinn4soh_full", "https://github.com/wang-fujin/PINN4SOH.git",
                  WANG_DATA_COMMIT, ["data/XJTU data", "Model/__init__.py", "Model/Model.py",
                                     "utils/__init__.py", "utils/util.py"])
    sparse_source(sources / "peng_srl_soh", "https://github.com/13927/srl-battery-soh.git",
                  XJTU_PENG2026_COMMIT,
                  ["battery_lab/__init__.py", "battery_lab/data_adapters.py", "battery_lab/protocols.py",
                   "battery_lab/temporal_features.py", "experiments/bexp50_linear_baseline.py",
                   "results/battery/bexp60_strict_tabpfn_cpu.jsonl",
                   "results/battery/bexp60_strict_tabpfn_cpu_summary.json",
                   "results/battery/bexp56_strict_rerun_summary.json"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xjtu-refit", type=Path, metavar="ARTIFACTS",
                        help="Prepare Wang XJTU CSVs, the Wang PINN source and Peng's code and split files")
    args = parser.parse_args()
    if args.xjtu_refit is None:
        prepare_liu()
    else:
        prepare_xjtu(args.xjtu_refit)


if __name__ == "__main__":
    main()
