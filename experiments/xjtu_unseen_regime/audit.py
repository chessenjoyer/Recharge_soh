"""Recheck immutable split membership, source statistics, temporal features and reported metrics."""

import argparse
from dataclasses import replace
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from experiments.xjtu_unseen_regime.run import (GROUPS, HERE, KEY, SPEC, Study, digest, save_frame,
                                               save_json, weights_on_inner)
from soh.peng.data import source_bounds

import numpy as np
import pandas as pd


def audit_matched(s, out, truth, outer):
    plan = json.loads((out / "matched_control_plan.json").read_bytes())
    counts = pd.read_csv(out / "matched_control_fits.csv").set_index(["group", "fold"])
    roster = json.loads((HERE.parent / "xjtu_pooled/results/plan.json").read_bytes())["batteries"]
    cells = {c.cell_id: c for c in s.get(GROUPS)}
    assert len(plan["folds"]) == len(counts) == 18
    queries = []
    for f in plan["folds"]:
        g, k = f["group"], f["fold"]
        allowed = {c for c, fold in roster[g]["development"].items() if fold == k}
        assert set(f["query"]) == allowed
        queries.extend(allowed)
        original = {c for c in cells if s.group[c] != g}
        added = set(s.allow[g]) - allowed
        deleted = set(f["removed_other_regimes"])
        assert deleted <= original and set(f["added_same_regime"]) == added
        assert set(f["train"]) == ((original - deleted) | added) and len(added) == len(deleted)
        assert len(f["train"]) == len(original) and allowed.isdisjoint(f["train"])
        per_mode = [len(set(s.allow[other]) & deleted) for other in GROUPS if other != g]
        assert max(per_mode) - min(per_mode) <= 1
        source = [cells[c] for c in f["train"]]
        row = counts.loc[(g, k)]
        assert row.seen_train_rows == sum(len(c.rows) for c in source)
        assert row.unseen_train_rows == sum(len(cells[c].rows) for c in original)
        assert row.source_bounds_sha256 == sha256(np.stack(source_bounds(source)).astype("<f8").tobytes()).hexdigest()
    assert len(queries) == len(set(queries)) == 42 and set(queries) == set(cells)
    seen = pd.read_csv(out / "matched_control_predictions.csv.gz").set_index(KEY).sort_index()
    t = truth.set_index(KEY).target.sort_index()
    old = outer[outer.seed == 0].set_index(KEY).catboost.sort_index()
    pd.testing.assert_index_equal(seen.index, t.index)
    pd.testing.assert_index_equal(seen.index, old.index)
    mode = pd.read_csv(out / "matched_control_mode.csv").set_index("group")
    cell = pd.read_csv(out / "matched_control_cell.csv").set_index(["group", "cell"])
    for label, pred in (("seen", seen.seen_catboost), ("unseen", old)):
        e = pred - t
        for metric, stat in (("rmse_pp", np.sqrt((e**2).groupby(["group", "cell"]).mean()) * 100),
                             ("mape_pct", (e / t).abs().groupby(["group", "cell"]).mean() * 100)):
            col = f"{label}_{metric}"
            np.testing.assert_allclose(stat, cell.loc[stat.index, col], rtol=0, atol=1e-10)
            by_group = stat.groupby("group").mean()
            np.testing.assert_allclose(by_group, mode.loc[by_group.index, col], rtol=0, atol=1e-10)
            np.testing.assert_allclose(by_group.mean(), mode.loc["macro", col], rtol=0, atol=1e-10)
    return {"fits": len(counts), "matched_cells": len(queries), "matched_rows": len(t), "seed": 0}


def audit(artifacts, out):
    s = Study(artifacts)
    weights = json.loads((out / "weights.json").read_bytes())
    fits = json.loads((out / "outer_fits.json").read_bytes())
    assert weights["identity"] == s.run_id
    assert fits["weights_sha256"] == digest(out / "weights.json")
    assert weights["inner_predictions_sha256"] == digest(out / "inner_predictions.csv.gz")
    assert fits["predictions_sha256"] == digest(out / "outer_predictions.csv.gz")
    assert len(weights["inner_fits"]) == 15
    assert len(fits["fits"]) == 6 * len(SPEC["outer_seeds"])
    assert len({tuple(x["withheld"]) for x in weights["inner_fits"]}) == 15
    assert {(f["outer"], f["seed"]) for f in fits["fits"]} == {
        (g, k) for g in GROUPS for k in SPEC["outer_seeds"]}
    for fit in [*weights["inner_fits"], *fits["fits"]]:
        withheld = fit["withheld"] if "withheld" in fit else [fit["outer"]]
        assert set(fit["train"]) == set(GROUPS) - set(withheld)
        sources = s.get(fit["train"])
        assert {c.cell_id for c in sources} == set(fit["source_cells"])
        assert not (set(fit["source_cells"]) & s.deny)
        assert fit["source_rows"] == sum(len(c.rows) for c in sources)
        lag = SPEC["mlp"]["physics_lag_rows"]
        assert fit["physics_pairs"] == sum(np.count_nonzero(c.rows[lag:] - c.rows[:-lag] == lag) for c in sources)
        bounds = source_bounds(sources)
        assert fit["source_bounds_sha256"] == sha256(np.stack(bounds).astype("<f8").tobytes()).hexdigest()

    inner = pd.read_csv(out / "inner_predictions.csv.gz")
    outer = pd.read_csv(out / "outer_predictions.csv.gz")
    truth = s.truth(GROUPS)
    assert set(truth.cell) == set(s.group)
    assert not inner.duplicated(["outer", *KEY]).any()
    assert not outer.duplicated(["seed", *KEY]).any()
    assert len(truth) == 17559 and len(outer) == len(SPEC["outer_seeds"]) * len(truth)
    assert len(inner) == 5 * len(truth)
    names = [*SPEC["components"], *SPEC["ensembles"]]
    cell_scores = pd.read_csv(out / "cell_seed.csv").set_index(["group", "cell", "seed", "model"])
    recomputed = []
    for g in GROUPS:
        fold = weights["outer_folds"][g]
        data = inner[inner.outer == g].merge(truth, on=KEY, validate="one_to_one")
        assert set(data.cell) == set(fold["cells"]) == set(truth[truth.group != g].cell)
        assert len(data) == fold["inner_rows"] == len(truth[truth.group != g])
        bounds = source_bounds(s.get(fold["training"]))
        for cell in s.get([g]):
            cut = len(cell.rows) // 2
            prefix = replace(cell, rows=cell.rows[:cut], X=cell.X[:cut])
            np.testing.assert_array_equal(s.features([prefix], bounds), s.features([cell], bounds)[:cut])
        group_preds = outer[outer.group == g].merge(truth, on=KEY, validate="many_to_one")
        for name, mix in fold["ensembles"].items():
            recompute = weights_on_inner(data, SPEC["ensembles"][name])
            assert recompute["weights"] == mix["weights"]
            np.testing.assert_allclose(recompute["inner_macro_rmse_pp"], mix["inner_macro_rmse_pp"], atol=1e-12)
            ensemble = sum(group_preds[n] * w for n, w in mix["weights"].items())
            np.testing.assert_allclose(ensemble, group_preds[name], rtol=0, atol=1e-12)
        for (cell, seed), rows in group_preds.groupby(["cell", "seed"]):
            assert len(rows) == len(truth[truth.cell == cell])
            for name in names:
                delta = rows[name].to_numpy() - rows.target.to_numpy()
                rmse = 100 * np.linalg.norm(delta) / np.sqrt(len(delta))
                mape = 100 * np.average(np.abs(delta / rows.target))
                actual = cell_scores.loc[(g, cell, seed, name)]
                assert actual.rows == len(rows)
                np.testing.assert_allclose([rmse, mape], [actual.rmse_pp, actual.mape_pct], rtol=0, atol=1e-10)
                recomputed.append((g, seed, name, rmse, mape))
    df = pd.DataFrame(recomputed, columns=["group", "seed", "model", "rmse_pp", "mape_pct"])
    cols = ["rmse_pp", "mape_pct"]
    mode_seed = df.groupby(["group", "seed", "model"])[cols].mean()
    mode = mode_seed.groupby(["group", "model"]).median()
    macro = mode.groupby("model").mean()
    for filename, level, ref in [("mode_seed.csv", ["group", "seed", "model"], mode_seed),
                                 ("mode.csv", ["group", "model"], mode), ("macro.csv", ["model"], macro)]:
        saved = pd.read_csv(out / filename).set_index(level)[cols].sort_index()
        pd.testing.assert_frame_equal(saved, ref.sort_index(), rtol=0, atol=1e-10)
    comparison = []
    for group, group_table in [*mode.groupby(level="group"), ("macro", macro)]:
        t = group_table if group == "macro" else group_table.droplevel("group")
        for model in names:
            for control in ("age_linear", "catboost", "mlp", "blend_control"):
                gain = 100 * (1 - t.loc[model] / t.loc[control])
                comparison.append(dict(group=group, model=model, control=control,
                                       rmse_gain_pct=gain.rmse_pp, mape_gain_pct=gain.mape_pct))
    save_frame(pd.DataFrame(comparison), out / "relative_to_controls.csv")
    save_json(out / "inputs.json", {"development_csv_sha256": {c.cell_id: digest(c.path) for c in s.get(GROUPS)},
              "temporal_features_sha256": digest(artifacts / "article_sources/peng_srl_soh/battery_lab/temporal_features.py"),
              "environment": {lib: version(lib) for lib in ("numpy", "pandas", "scikit-learn", "torch", "catboost")}})
    report = {"development_batteries": 42, "excluded_published_holdout": 13, "development_rows": len(truth),
              "prefix_invariance_cells": 42, "inner_fit_sets": 15, "inner_directional_folds": 30,
              "outer_fits": len(fits["fits"]), "inner_predictions_rows": len(inner),
              "outer_predictions_rows": len(outer), "cell_seed_model_metrics_checked": len(recomputed),
              "split_bounds_pair_weights_blends_metrics": "passed"}
    if (out / "matched_control_mode.csv").is_file():
        report["matched_control"] = audit_matched(s, out, truth, outer)
    save_json(out / "audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, required=True)
    p.add_argument("--output", default=HERE / "results", type=Path)
    args = p.parse_args()
    audit(args.artifacts, args.output)
