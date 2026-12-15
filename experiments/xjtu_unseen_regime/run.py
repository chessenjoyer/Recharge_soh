"""Nested leave-one-regime-out experiment. Execute from the repository root with -B."""

import argparse
from functools import cached_property
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import GROUPS, KEY
from experiments.xjtu_unseen_regime.models import ModelSet
from soh.peng.data import Cell, author_api, build_features, cell_rows, source_bounds, targets

HERE = Path(__file__).resolve().parent
SPEC_FILE = HERE / "protocol.json"
SPEC = json.loads(SPEC_FILE.read_bytes())
SCORES = ["rmse_pp", "mape_pct"]
ENCODING = "utf-8"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    encoded = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temp = path.with_suffix(".tmp")
    temp.write_text(encoded, encoding=ENCODING)
    temp.replace(path)


def save_frame(frame, path):
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False, compression="gzip" if path.suffix == ".gz" else None)
    temp.replace(path)


class Study:
    def __init__(self, artifacts):
        roster = json.loads((HERE.parent / "xjtu_pooled/results/plan.json").read_bytes())["batteries"]
        if set(roster) != set(GROUPS):
            raise ValueError("Unexpected XJTU regimes")
        self.allow = {g: list(roster[g]["development"]) for g in GROUPS}
        self.deny = {c for data in roster.values() for c in data["test"]}
        self.group = {c: g for g, ids in self.allow.items() for c in ids}
        if len(self.deny) != 13 or len(self.group) != 42 or set(self.group) & self.deny:
            raise ValueError("Development / published holdout roster mismatch")
        sources = artifacts.resolve() / "article_sources"
        self.api = author_api(sources / "peng_srl_soh")
        self.folder = sources / "wang_pinn4soh_full/data/XJTU data"
        self.cells = {}

    def get(self, groups):
        cells = []
        for g in groups:
            for name in self.allow[g]:
                if name in self.deny or name not in self.group:
                    raise ValueError("Battery outside development roster")
                if name not in self.cells:
                    path = self.folder / (name + ".csv")
                    columns = self.api.data.FEATURE_COLS
                    raw = pd.read_csv(path, usecols=columns)[columns].to_numpy(dtype=float)
                    rows = np.flatnonzero(np.isfinite(raw).all(axis=1))
                    self.cells[name] = Cell(name, path, raw[rows], rows)
                cells.append(self.cells[name])
        return cells

    def keys(self, cells):
        names, rows = cell_rows(cells)
        return pd.DataFrame({"group": [self.group[n] for n in names], "cell": names, "original_row": rows})

    def features(self, cells, bounds):
        x = build_features(cells, *bounds, ("history",), self.api, age_last=False)["history"]
        if x.shape[1] != 81 or not np.isfinite(x).all():
            raise ValueError("Expected finite 81D history-only features")
        return x

    def predict(self, train, queries, seed):
        if set(train) & set(queries) or set(train) | set(queries) != set(GROUPS):
            raise ValueError("Leakage or missing regime")
        source = self.get(train)
        ids = self.keys(source)
        bounds = source_bounds(source)
        x = self.features(source, bounds)
        model = ModelSet(x, targets(source, SPEC["nominal_Ah"]), ids.cell.to_numpy(), ids.group.to_numpy(),
                         ids.original_row.to_numpy(), seed, SPEC)
        audit = {"train": list(train), "source_cells": [c.cell_id for c in source],
                 "seed": seed, "source_rows": len(ids), "physics_pairs": model.pair_count,
                 "source_bounds_sha256": sha256(np.stack(bounds).astype("<f8").tobytes()).hexdigest()}
        result = {}
        for g in queries:
            held = self.get([g])
            if {c.cell_id for c in held} & set(audit["source_cells"]):
                raise ValueError("Battery overlap")
            result[g] = self.keys(held).assign(**model.predict(self.features(held, bounds)))
        return result, audit

    def truth(self, groups):
        held = self.get(groups)
        return self.keys(held).assign(target=targets(held, SPEC["nominal_Ah"]))

    @cached_property
    def run_id(self):
        return {"config": digest(SPEC_FILE), "run": digest(HERE / "run.py"),
                "models": digest(HERE / "models.py"), "development": self.allow, "excluded": sorted(self.deny),
                "columns": list(self.api.data.FEATURE_COLS)}


def simplex(names, divisions):
    for parts in product(range(divisions + 1), repeat=len(names) - 1):
        last = divisions - sum(parts)
        if last >= 0:
            yield np.array([*parts, last]) / divisions


def weights_on_inner(frame, names):
    # Each matrix is the mean residual cross-product for a single validation cell.
    # sqrt(w.T @ matrix @ w) is exactly the RMSE of this cell's blended prediction.
    matrices, group_ids = [], []
    for (group, _), cell in frame.groupby(["group", "cell"], sort=True):
        residual = cell[names].to_numpy() - cell.target.to_numpy()[:, None]
        matrices.append(residual.T @ residual / len(residual))
        group_ids.append(group)
    group_ids = np.array(group_ids)
    group_weights = np.array([1. / (len(set(group_ids)) * sum(group_ids == g)) for g in group_ids])
    best_key = None
    for w in simplex(names, SPEC["simplex_divisions"]):
        by_cell = np.sqrt(np.maximum(np.einsum("i,kij,j->k", w, matrices, w), 0.))
        objective = float(100 * group_weights @ by_cell)
        key = (objective, np.count_nonzero(w), *(-w))
        if best_key is None or key < best_key:
            best_key = key
            best = {"weights": dict(zip(names, map(float, w))), "inner_macro_rmse_pp": objective}
    return best


def inner(study, out):
    parts = {g: [] for g in GROUPS}
    audits = []
    for a, b in combinations(GROUPS, 2):
        train = [g for g in GROUPS if g not in (a, b)]
        preds, audit = study.predict(train, (a, b), SPEC["inner_seed"])
        audits.append(dict(audit, withheld=[a, b]))
        for outer, val in ((a, b), (b, a)):
            parts[outer].append(preds[val].assign(outer=outer))
        print(f"inner fits complete for withheld {a}, {b}", flush=True)
    inner_frame = pd.concat([pd.concat(parts[g]) for g in GROUPS], ignore_index=True)
    if inner_frame.duplicated(["outer", *KEY]).any():
        raise ValueError("Duplicated inner validation prediction")
    save_frame(inner_frame, out / "inner_predictions.csv.gz")
    folds = {}
    for outer in GROUPS:
        groups = [g for g in GROUPS if g != outer]
        val = inner_frame[inner_frame.outer == outer].drop(columns="outer")
        truth = study.truth(groups)
        val = val.merge(truth, on=KEY, how="outer", validate="one_to_one", indicator=True)
        if not (val._merge == "both").all() or set(val.group) != set(groups) or outer in set(val.group):
            raise ValueError("Inner validation coverage mismatch")
        folds[outer] = {"training": groups, "inner_rows": len(val), "cells": sorted(set(val.cell)),
                        "ensembles": {label: weights_on_inner(val, models)
                                      for label, models in SPEC["ensembles"].items()}}
    save_json(out / "weights.json", {"identity": study.run_id, "inner_fits": audits, "outer_folds": folds,
                                      "inner_predictions_sha256": digest(out / "inner_predictions.csv.gz")})


def outer(study, out):
    plan = json.loads((out / "weights.json").read_bytes())
    if plan["identity"] != study.run_id or plan["inner_predictions_sha256"] != digest(out / "inner_predictions.csv.gz"):
        raise ValueError("Frozen weights / inputs changed")
    frames, audits = [], []
    for g, fold in plan["outer_folds"].items():
        for seed in SPEC["outer_seeds"]:
            preds, audit = study.predict(fold["training"], [g], seed)
            frame = preds[g]
            for name, mix in fold["ensembles"].items():
                w = mix["weights"]
                frame[name] = frame[list(w)].to_numpy() @ np.array(list(w.values()))
            frames.append(frame.assign(seed=seed))
            audits.append(dict(audit, outer=g, outer_cells=study.allow[g], outer_rows=len(frame)))
            print(f"outer {g}, seed={seed}, {len(frame)} predictions", flush=True)
    frame = pd.concat(frames, ignore_index=True)
    if frame.duplicated(["seed", *KEY]).any():
        raise ValueError("Duplicated prediction")
    save_frame(frame, out / "outer_predictions.csv.gz")
    save_json(out / "outer_fits.json", {"weights_sha256": digest(out / "weights.json"),
              "predictions_sha256": digest(out / "outer_predictions.csv.gz"), "fits": audits})


def score(study, out):
    fits = json.loads((out / "outer_fits.json").read_bytes())
    if (fits["weights_sha256"] != digest(out / "weights.json")
            or fits["predictions_sha256"] != digest(out / "outer_predictions.csv.gz")):
        raise ValueError("Predictions or weights changed")
    preds = pd.read_csv(out / "outer_predictions.csv.gz")
    truth = study.truth(GROUPS)
    names = [*SPEC["components"], *SPEC["ensembles"]]
    cells = []
    for seed, frame in preds.groupby("seed"):
        frame = frame.merge(truth, how="outer", on=KEY, validate="one_to_one", indicator=True)
        if not (frame._merge == "both").all():
            raise ValueError("Outer target coverage mismatch")
        for (group, cell), rows in frame.groupby(["group", "cell"]):
            for name in names:
                e = rows[name] - rows.target
                cells.append({"group": group, "cell": cell, "seed": seed, "model": name, "rows": len(rows),
                              "rmse_pp": 100 * np.sqrt(np.mean(e * e)), "mape_pct": 100 * np.mean(abs(e) / rows.target)})
    cells = pd.DataFrame(cells)
    if set(cells.cell) & study.deny or len(cells) != 42 * len(SPEC["outer_seeds"]) * len(names):
        raise ValueError("Evaluation coverage mismatch")
    by_seed = cells.groupby(["group", "seed", "model"])[SCORES].mean().reset_index()
    by_mode = by_seed.groupby(["group", "model"])[SCORES].median().reset_index()
    counts = truth.groupby("group").agg(cells=("cell", "nunique"), rows=("cell", "size"))
    by_mode = by_mode.join(counts, on="group")
    overall = by_mode.groupby("model")[SCORES].mean()
    for ref in ("catboost", "blend_control", "mlp"):
        for metric in SCORES:
            overall[f"{metric}_gain_pct_vs_{ref}"] = 100 * (1 - overall[metric] / overall.loc[ref, metric])
    for filename, frame in (("cell_seed.csv", cells), ("mode_seed.csv", by_seed),
                            ("mode.csv", by_mode), ("macro.csv", overall.reset_index())):
        save_frame(frame, out / filename)
    print(overall[SCORES].to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--output", default=HERE / "results", type=Path)
    parser.add_argument("--stage", choices=("all", "inner", "predict", "score"), default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    study = Study(args.artifacts)
    with threadpool_limits(limits=SPEC["thread_limit"]):
        for name, fn in (("inner", inner), ("predict", outer), ("score", score)):
            if args.stage in ("all", name):
                fn(study, args.output)


if __name__ == "__main__":
    main()
