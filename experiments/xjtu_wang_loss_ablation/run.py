"""Fit the four locked Wang loss settings using the release's training loop."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.xjtu_capacity.heldout import locked_recipe
from experiments.xjtu_pooled.protocol import KEY, Protocol, flatten
from experiments.xjtu_pooled_physics import paper_models
from soh.cycle_data import verify_commit


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PLAN_PATH = ROOT / "plan.json"
PLAN_SHA = "226bf133c7638642cb7687371424a9758172af142fc2af06c0beb43025019b51"
MODEL = "wang_pinn4soh"


def plan_hash():
    return hashlib.sha256(PLAN_PATH.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def pair_digest(cells, seed):
    indices = paper_models.training_pairs(cells, seed)
    labels = [(c.cell_id, int(r)) for c in cells for r in c.rows]
    pairs = []
    for pos in indices:
        cell, row = labels[pos]
        assert labels[pos + 1] == (cell, row + 1)
        pairs.append((cell, row, row + 1))
    assert len(set(pairs)) == paper_models.PAIRS
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS, help="Results directory; an empty directory starts a fresh fit")
    parser.add_argument("--stage", choices=("all", "oof", "test"), default="all")
    args = parser.parse_args()
    assert plan_hash() == PLAN_SHA
    plan = json.loads(PLAN_PATH.read_bytes())
    recipe = locked_recipe()
    assert plan["weights"] == recipe["weights"]
    assert plan["fixed_variants"] == {k: v for k, v in recipe["variants"].items() if k != MODEL}
    sources = args.artifacts.resolve() / "article_sources"
    verify_commit(sources / "peng_srl_soh", plan["peng_commit"])
    wang = sources / "wang_pinn4soh_full"
    create, commit = paper_models.load_model_factory(MODEL, wang)
    assert commit == plan["wang_commit"]
    budget = plan["budget"]
    assert (paper_models.PAIRS, paper_models.BATCH, paper_models.EPOCHS, paper_models.PATIENCE) == (
        budget["pairs"], budget["batch"], budget["max_epochs"], budget["patience"])
    torch.set_num_threads(budget["torch_threads"])
    torch.set_num_interop_threads(1)
    probe = create()
    assert Path(inspect.getsourcefile(type(probe))).resolve() == (wang / "Model/Model.py").resolve()
    assert all(p.device.type == budget["device"] for p in probe.parameters())
    del probe
    protocol = Protocol(args.artifacts)
    directory = args.output / "fits"
    directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.stage in ("all", "oof"):
        jobs.extend((fold, plan["oof_seed"]) for fold in plan["oof_folds"])
    if args.stage in ("all", "test"):
        jobs.extend((None, seed) for seed in plan["test_seeds"])
    for fold, seed in jobs:
        expected = None
        prefix = f"oof_f{fold}" if fold is not None else f"test_s{seed}"
        for variant, (alpha, beta) in plan["variants_alpha_beta"].items():
            path = directory / f"{prefix}_{variant}.csv.gz"
            meta = directory / f"{prefix}_{variant}.json"
            if not (path.is_file() and meta.is_file()):
                start = time.monotonic()
                def factory():
                    instance = create()
                    instance.alpha, instance.beta = alpha, beta
                    return instance
                frame, rec = paper_models.evaluate(protocol, MODEL, factory, fold, seed)
                source = flatten(protocol.split(fold)[0])
                inner = [c for c in source if c.cell_id not in rec["inner_stop"]]
                rec.update(plan_sha256=plan_hash(), alpha=alpha, beta=beta, variant=variant,
                           inner_pairs_sha256=pair_digest(inner, seed), refit_pairs_sha256=pair_digest(source, seed),
                           seconds=round(time.monotonic()-start, 3), torch_version=torch.__version__)
                frame = frame.rename(columns={MODEL: "prediction"}).set_index(KEY, verify_integrity=True).sort_index()
                assert np.isfinite(frame.to_numpy()).all()
                tmp_csv, tmp_meta = path.with_suffix(".tmp"), meta.with_suffix(".tmp")
                frame.to_csv(tmp_csv, compression={"method": "gzip", "mtime": 0}, float_format="%.17g")
                rec["prediction_csv_sha256"] = hashlib.sha256(tmp_csv.read_bytes()).hexdigest()
                tmp_meta.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_csv, path)
                os.replace(tmp_meta, meta)
            rec = json.loads(meta.read_bytes())
            assert rec["plan_sha256"] == plan_hash() and rec["prediction_csv_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            assert (rec["alpha"], rec["beta"], rec["seed"], rec["fold"]) == (alpha, beta, seed, fold)
            identity = {k: rec[k] for k in ("source", "heldout", "inner_stop", "inner_pairs_sha256", "refit_pairs_sha256")}
            if expected is not None:
                assert identity == expected
            expected = identity
            assert not set(rec["source"]) & set(rec["heldout"]) and set(rec["inner_stop"]) < set(rec["source"])
            print(f"{prefix} {variant}: epoch {rec['best_epoch']}/{rec['stopped_epoch']}, {rec['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
