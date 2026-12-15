"""Paired, battery-count matched CatBoost comparison against original LORO seed 0."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from experiments.xjtu_unseen_regime.run import GROUPS, HERE, KEY, SPEC, Study, digest, save_frame, save_json
from soh.peng.data import source_bounds, targets

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def ordering(ids, *salt):
    def key(name):
        return sha256("/".join(("matched-v1", *salt, name)).encode()).hexdigest()
    return sorted(ids, key=key)


def plan_for(study, out):
    roster = json.loads((HERE.parent / "xjtu_pooled/results/plan.json").read_bytes())["batteries"]
    entries = []
    for group in GROUPS:
        others = [g for g in GROUPS if g != group]
        for fold in range(3):
            in_group = roster[group]["development"]
            query = [c for c, f in in_group.items() if f == fold]
            added = [c for c, f in in_group.items() if f != fold]
            source = [c for g in others for c in study.allow[g]]
            priority = ordering(others, group, str(fold), "order-of-groups")
            candidates = {g: ordering(study.allow[g], group, str(fold), g) for g in others}
            removed = [candidates[priority[j % len(others)]][j // len(others)] for j in range(len(added))]
            expected = (set(source) - set(removed)) | set(added)
            train = [c for g in GROUPS for c in study.allow[g] if c in expected]
            assert len(train) == len(source) and len(removed) == len(added) == len(set(removed))
            assert set(query).isdisjoint(train) and study.deny.isdisjoint([*train, *query])
            assert set(map(study.group.get, train)) == set(GROUPS)
            entries.append(dict(group=group, fold=fold, train=train, query=query,
                                added_same_regime=added, removed_other_regimes=removed,
                                unseen_training_batteries=len(source)))
    return {"procedure": "supplementary CatBoost known-regime control defined after the LORO experiment; "
                         "seed 0, same evaluation rows, original battery folds, round-robin donor regimes "
                         "with SHA256-sorted regime and battery lists, counts matched per fit",
            "seed": 0, "catboost": SPEC["catboost"], "roster": study.run_id["development"],
            "code_sha256": digest(HERE / "matched_control.py"), "protocol_sha256": study.run_id["config"],
            "prior_predictions_sha256": digest(out / "outer_predictions.csv.gz"), "folds": entries}


def predict_control(study, out):
    plan = json.loads((out / "matched_control_plan.json").read_bytes())
    assert plan == plan_for(study, out)
    all_cells = {cell.cell_id: cell for cell in study.get(GROUPS)}
    frames, counts = [], []
    for fold in plan["folds"]:
        source = [all_cells[c] for c in fold["train"]]
        query = [all_cells[c] for c in fold["query"]]
        group, n = fold["group"], fold["fold"]
        keys = study.keys(source)
        bounds = source_bounds(source)
        x = study.features(source, bounds)
        y = targets(source, SPEC["nominal_Ah"])
        n_groups = keys.groupby("group").cell.nunique()
        n_rows = keys.groupby("cell").size()
        weights = 1. / (keys.group.map(n_groups) * keys.cell.map(n_rows)).to_numpy()
        weights /= weights.mean()
        model = CatBoostRegressor(**plan["catboost"], random_seed=plan["seed"], thread_count=2,
                                  task_type="CPU", verbose=False, allow_writing_files=False)
        model.fit(x, y, sample_weight=weights)
        prediction = model.predict(study.features(query, bounds), thread_count=2)
        frames.append(study.keys(query).assign(fold=n, seen_catboost=prediction))
        counts.append(dict(group=group, fold=n, test_batteries=len(query), test_rows=len(prediction),
                           train_batteries=len(source), seen_train_rows=len(x),
                           unseen_train_rows=sum(len(c.rows) for c in all_cells.values() if study.group[c.cell_id] != group),
                           source_bounds_sha256=sha256(np.stack(bounds).astype("<f8").tobytes()).hexdigest()))
        print(f"known regime {group}, battery fold {n}, {len(source)} source cells", flush=True)
    frame = pd.concat(frames, ignore_index=True)
    assert not frame.duplicated(KEY).any() and len(frame) == 17559
    save_frame(frame, out / "matched_control_predictions.csv.gz")
    save_frame(pd.DataFrame(counts), out / "matched_control_fits.csv")
    save_json(out / "matched_control_hashes.json", {"plan": digest(out / "matched_control_plan.json"),
              "predictions": digest(out / "matched_control_predictions.csv.gz"),
              "fits": digest(out / "matched_control_fits.csv")})


def score_control(study, out):
    plan = json.loads((out / "matched_control_plan.json").read_bytes())
    assert plan == plan_for(study, out)
    locks = json.loads((out / "matched_control_hashes.json").read_bytes())
    assert locks == {"plan": digest(out / "matched_control_plan.json"),
                     "predictions": digest(out / "matched_control_predictions.csv.gz"),
                     "fits": digest(out / "matched_control_fits.csv")}
    unseen = pd.read_csv(out / "outer_predictions.csv.gz", usecols=[*KEY, "seed", "catboost"])
    unseen = unseen.loc[unseen.seed == plan["seed"]].rename(columns={"catboost": "unseen_catboost"})
    seen = pd.read_csv(out / "matched_control_predictions.csv.gz")
    truth = study.truth(GROUPS)
    frame = seen.merge(unseen, on=KEY, how="outer", validate="one_to_one").merge(truth, on=KEY, how="outer",
                                                                               validate="one_to_one")
    assert not frame.isna().any().any() and set(frame.cell) == set(study.group)
    rows = []
    for (group, cell, fold), part in frame.groupby(["group", "cell", "fold"]):
        row = dict(group=group, cell=cell, fold=fold, rows=len(part), seed=plan["seed"])
        for exposure in ("unseen", "seen"):
            error = part[f"{exposure}_catboost"] - part.target
            row[f"{exposure}_rmse_pp"] = 100 * np.sqrt((error**2).mean())
            row[f"{exposure}_mape_pct"] = 100 * (abs(error) / part.target).mean()
        rows.append(row)
    by_cell = pd.DataFrame(rows)
    assert len(by_cell) == 42
    primary = ["unseen_rmse_pp", "seen_rmse_pp", "unseen_mape_pct", "seen_mape_pct"]
    mode = by_cell.groupby("group")[primary].mean()
    base = pd.read_csv(out / "mode_seed.csv")
    base = base[(base.seed == plan["seed"]) & (base.model == "catboost")].set_index("group")
    np.testing.assert_allclose(mode[["unseen_rmse_pp", "unseen_mape_pct"]], base.loc[mode.index, ["rmse_pp", "mape_pct"]])
    mode["cells"] = by_cell.groupby("group").size()
    mode["rows"] = by_cell.groupby("group").rows.sum()
    mode.loc["macro", primary] = mode[primary].mean()
    mode.loc["macro", ["cells", "rows"]] = [42, len(frame)]
    mode[["cells", "rows"]] = mode[["cells", "rows"]].astype(int)
    mode["seed"] = plan["seed"]
    for table in (mode, by_cell):
        table["rmse_transfer_penalty_pct"] = 100 * (table.unseen_rmse_pp / table.seen_rmse_pp - 1)
        table["mape_transfer_penalty_pct"] = 100 * (table.unseen_mape_pct / table.seen_mape_pct - 1)
    save_frame(by_cell, out / "matched_control_cell.csv")
    mode = mode.reset_index()[["group", "cells", "rows", "seed", *primary,
                               "rmse_transfer_penalty_pct", "mape_transfer_penalty_pct"]]
    save_frame(mode, out / "matched_control_mode.csv")
    print(mode.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--stage", choices=("all", "plan", "predict", "score"), default="all")
    args = parser.parse_args()
    study = Study(args.artifacts)
    with threadpool_limits(limits=SPEC["thread_limit"]):
        if args.stage in ("plan", "all"):
            save_json(args.output / "matched_control_plan.json", plan_for(study, args.output))
        if args.stage in ("predict", "all"):
            predict_control(study, args.output)
        if args.stage in ("score", "all"):
            score_control(study, args.output)
