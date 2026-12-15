"""Check Peng's XJTU splits, test for data leakage from later cycles and recompute scores."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.xjtu_pooled.audit import SENSORS
from experiments.xjtu_pooled.protocol import GROUPS, KEY, Protocol, flatten

RESULTS = Path(__file__).parent / "results"


def original_rows(artifacts):
    """Recover Peng's cell IDs and CSV row numbers using the 16 sensor columns to filter rows."""
    data = artifacts / "article_sources"
    records = data / "peng_srl_soh/results/battery/bexp60_strict_tabpfn_cpu.jsonl"
    frames, seen_groups, seen_cells = [], set(), set()
    with records.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            group = row["unit"]
            if group not in GROUPS or row["seed"] != 0 or row["view"] != "raw":
                continue
            assert row["reader"] == "strict_online" and group not in seen_groups
            seen_groups.add(group)
            prior = artifacts / "soh_peng_full_20261201" / group / "selection.json"
            folds = json.loads(prior.read_bytes())["folds"]
            dev = set(row["rows_kept"]) - set(row["per_cell"])
            fold_of = {}
            for fold, split in enumerate(folds):
                source, val = set(split["source"]), set(split["valid"])
                assert source.isdisjoint(val) and source | val == dev and not fold_of.keys() & val
                fold_of.update(dict.fromkeys(val, fold))
            assert len(folds) == 3 and fold_of.keys() == dev
            for cell, count in row["rows_kept"].items():
                assert cell not in seen_cells
                seen_cells.add(cell)
                raw = pd.read_csv(data / "wang_pinn4soh_full/data/XJTU data" / f"{cell}.csv")
                kept = np.flatnonzero(np.isfinite(raw[SENSORS].to_numpy()).all(axis=1))
                assert len(kept) == count and kept[0] == row["first_record_index"][cell]
                frames.append(pd.DataFrame({"group": group, "cell": cell, "original_row": kept,
                    "target": raw.capacity.to_numpy()[kept] / 2., "fold": fold_of.get(cell, -1)}))
    assert seen_groups == set(GROUPS)
    rows = pd.concat(frames).set_index(KEY, verify_integrity=True).sort_index()
    for data, n, batteries in ((rows[rows.fold >= 0], 17559, 42), (rows[rows.fold == -1], 5587, 13)):
        assert len(data) == n and data.index.get_level_values("cell").nunique() == batteries
        assert (np.isfinite(data.target) & (data.target > 0)).all()
    return rows


def challenge_reader(artifacts, rows):
    import torch
    from soh.peng import liu_models
    from experiments.xjtu_pooled_physics import filters, paper_models, pi_transformer, recharge_models
    from benchmarks.peng_charge_articles import windows
    from soh.causal_capacity import charge_views
    from soh.peng import exposure, neural_exposure
    from soh.peng.data import source_bounds, targets, training_context
    from soh.xjtu.xjtu_rw_neural_filter import make_inputs

    torch.set_num_threads(1)
    p = Protocol(artifacts)
    for fold in (0, 1, 2, None):
        source, query = map(flatten, p.split(fold))
        q_fold = -1 if fold is None else fold
        expected = set(rows[rows.fold == q_fold].index.get_level_values("cell"))
        dev = set(rows[rows.fold >= 0].index.get_level_values("cell"))
        assert {c.cell_id for c in query} == expected
        assert {c.cell_id for c in source} == dev - expected
        for cell in query:
            raw_file = pd.read_csv(cell.path, usecols=SENSORS)[SENSORS].to_numpy()
            np.testing.assert_array_equal(cell.rows, np.flatnonzero(np.isfinite(raw_file).all(axis=1)))
            np.testing.assert_array_equal(cell.X, raw_file[cell.rows])
        # Block access to query labels and check that later cycles cannot change earlier features.
        sentinel = Path("missing-query-labels.csv")
        query = [replace(c, path=sentinel) for c in query]
        prefix = [replace(c, X=c.X[:len(c.X)//2], rows=c.rows[:len(c.X)//2]) for c in query]
        x, _, _, q = p.design(source, query, tagged=True)
        _, _, _, q_short = p.design(source, prefix, tagged=True)
        raw = np.concatenate([c.X for c in source])
        lo, span = raw.min(0), np.ptp(raw, axis=0)
        span[span == 0] = 1.
        norm = 2 * (np.concatenate([c.X for c in query]) - lo) / span - 1
        np.testing.assert_allclose(x[:, :16], 2*(raw-lo)/span-1, rtol=0, atol=1e-12)
        np.testing.assert_allclose(q[:, :16], norm, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(q[:, 16], np.concatenate([np.arange(len(c.rows))/200. for c in query]))
        indices = np.concatenate([np.arange(len(c.X)) < len(c.X)//2 for c in query])
        np.testing.assert_array_equal(q[indices], q_short)
        # Both adapters should produce the same 16 scaled readings and cycle index.
        _, context = training_context(p.api, targets(source, 2.), 42)
        liu_query = liu_models.matrices(source, query, p.api, 2., 42, context, "cpu")[-1].numpy()
        paper_query = paper_models.design(p, source, query, 42)[-1].numpy()
        expected_design = np.column_stack((norm, q[:, 16])).astype("float32")
        np.testing.assert_array_equal(liu_query, expected_design)
        np.testing.assert_array_equal(paper_query, expected_design)
        tagged = [recharge_models.tagged_cells(p, cells) for cells in (source, query, prefix)]
        fit_bounds = source_bounds(tagged[0])
        full, cut = (windows(c, fit_bounds) for c in tagged[1:])
        np.testing.assert_array_equal(full[indices], cut)
        full, cut = (pi_transformer.windows(c, fit_bounds) for c in tagged[1:])
        for tensor, expected_tensor in zip(full, cut, strict=True):
            np.testing.assert_array_equal(tensor.numpy()[indices], expected_tensor.numpy())
        np.testing.assert_array_equal(full[0].numpy()[:, -1, -1],
            (np.concatenate([c.rows for c in query])/200.).astype("float32"))
        full, cut = (charge_views(c, *fit_bounds)["trend"] for c in tagged[1:])
        np.testing.assert_allclose(full[indices], cut, atol=1e-10, rtol=0)
        regimes = exposure.fit_regimes(np.concatenate([c.X for c in tagged[0]])[::25], 42)
        full, cut = (neural_exposure.fingerprint_design(c, regimes) for c in tagged[1:])
        for array, expected_array in zip(full, cut, strict=True):
            np.testing.assert_allclose(array[indices], expected_array, atol=1e-10, rtol=0)
        # A synthetic anchor isolates the filter inputs from the fitted model.
        sentinel_anchor = np.sin(np.arange(len(norm)) / 20) * .06 + .9
        full, cut = (make_inputs(*filters.frame(p, c), anchor) for c, anchor in
                     ((query, sentinel_anchor), (prefix, sentinel_anchor[indices])))
        for key in full:
            np.testing.assert_array_equal(full[key][indices], cut[key])

        # Check the inner folds without training CatBoost.
        visited = []

        def guarded_anchor(protocol, train, held, seed):
            a, b = [{c.cell_id for c in side} for side in (train, held)]
            current = {c.cell_id for c in source}
            assert a | b == current and a.isdisjoint(b) and not expected & (a | b)
            visited.extend(b)
            return np.zeros(sum(len(c.X) for c in held))

        with patch.object(filters, "anchor", guarded_anchor):
            filters.crossfit(p, source, 42)
        assert sorted(visited) == sorted(c.cell_id for c in source)


def predictions(path, truth, is_oof):
    table = pd.read_csv(path).set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(table.index, truth.index)
    np.testing.assert_allclose(table.target, truth.target, rtol=0, atol=1e-7)
    if is_oof:
        np.testing.assert_array_equal(table.fold, truth.fold)
    values = table.drop(columns=["target", "fold"] if is_oof else ["target"])
    if not values.columns.size or not np.isfinite(values).all().all():
        raise ValueError(f"{path}: missing or invalid forecasts")
    return values


def check_families(results, rows, partial=False):
    from experiments.xjtu_pooled_physics.blend import FILES
    dev, test = rows[rows.fold >= 0], rows[rows.fold == -1]
    oof_files = sorted(results.glob("*_validation.csv.gz"))
    test_files = sorted(results.glob("*_test.csv.gz"))
    oof = {p.name.removesuffix("_validation.csv.gz"): p for p in oof_files}
    external = {p.name.removesuffix("_test.csv.gz"): p for p in test_files}
    if not partial and (not oof or oof.keys() != external.keys()):
        raise ValueError(f"Unpaired prediction files: {oof.keys() ^ external.keys()}")
    if not partial and not set(FILES) <= oof.keys():
        raise ValueError(f"Registered prediction families missing: {set(FILES) - oof.keys()}")
    for family in sorted(oof.keys() | external.keys()):
        if family in oof:
            cols = predictions(oof[family], dev, True).columns
            if family in FILES and set(cols) != set(FILES[family]):
                raise ValueError(f"{family}: OOF columns differ from registered models")
        if family in external:
            test_cols = predictions(external[family], test, False).columns
            if family in oof and set(test_cols) != {f"{m}__s{s}" for m in cols for s in range(5)}:
                raise ValueError(f"{family}: expected five test refits per OOF model")
    print(f"Keyed predictions: {len(oof)} OOF families, {len(external)} test families.")


def verify_stopping(results, rows):
    def rosters(fold):
        source = rows[(rows.fold >= 0) & (rows.fold != fold)]
        held = rows[rows.fold == fold]
        return (set(source.index.get_level_values("cell")), set(held.index.get_level_values("cell")))
    for path in sorted(results.glob("*_cache/*/split.json")):
        split = json.loads(path.read_bytes())
        source, query = rosters(-1 if split["fold"] is None else split["fold"])
        fit, stop = set(split["fit_cells"]), set(split["stop_cells"])
        assert fit | stop == source and fit.isdisjoint(stop) and set(split["query_cells"]) == query
    for path in sorted(results.glob("*_protocol.json")):
        for info in json.loads(path.read_bytes()).get("fits", []):
            source, held = rosters(-1 if info["fold"] is None else info["fold"])
            assert source == set(info["source"]) and held == set(info["heldout"])
            assert set(info["inner_stop"]) < source and info["best_epoch"] > 0
    for stage in ("select", "score"):
        path = results / f"filter_{stage}_epochs.json"
        if not path.exists():
            continue
        checks = json.loads(path.read_bytes())
        assert len(checks) == (9 if stage == "select" else 15)
        for record in checks:
            key = record["split"]
            source, held = rosters(-1 if key == "test" else int(key[-1]))
            fit, stop = set(record["fit_cells"]), set(record["stopping_cells"])
            assert len(stop) == 6 and fit | stop == source and fit.isdisjoint(stop)
            assert source.isdisjoint(held) and 0 < record["best_epoch"] <= record["stop_epoch"] <= 200


def score_array(truth, predicted, *, macro):
    e = predicted - truth.to_numpy()
    if not macro:
        return np.array([100*np.sqrt(np.mean(e**2)), 100*np.mean(np.abs(e)/truth)])
    parts = pd.DataFrame({"sq": e**2, "rel": np.abs(e)/truth.to_numpy()}, index=truth.index)
    per_cell = parts.groupby(level="cell").mean()
    return 100 * np.array([np.sqrt(per_cell.sq).mean(), per_cell.rel.mean()])


def verify_selector(results):
    from experiments.xjtu_pooled_physics import blend
    from soh.constants import PROCESSED_RESULTS

    plan = json.loads((results / "weights.json").read_bytes())
    # The published CSV mixes validation and test scores. Require an explicit column list.
    read_csv = pd.read_csv
    whitelist = {(results / f"{family}_validation.csv.gz").resolve() for family in blend.FILES}
    whitelist |= {(blend.PREVIOUS / name).resolve() for name in
                  ("validation_predictions.csv.gz", "tabpfn_validation_predictions.csv.gz")}

    def validation_only(path, *args, **kwargs):
        if Path(path).resolve() == (PROCESSED_RESULTS / "peng_online_selection/comparison.csv").resolve():
            columns = kwargs.get("usecols")
            if not isinstance(columns, (tuple, list, set)) or not columns or any(
                    c != "group" and not c.startswith("val_") for c in columns):
                raise ValueError("Access to published test metrics during selection")
        elif Path(path).resolve() not in whitelist:
            raise ValueError(f"Selector accessed a non-validation file: {path}")
        return read_csv(path, *args, **kwargs)

    with patch.object(pd, "read_csv", validation_only):
        replay = blend.select(results)
        if replay != plan:
            raise ValueError("Frozen weights cannot be recreated from OOF alone")
    print("Replayed group and shared weights and deployment choices from validation-only inputs.")
    return plan


def rescore(results, rows, plan):
    from experiments.xjtu_pooled_physics import blend
    from soh.constants import PROCESSED_RESULTS

    dev, test = [blend.load_predictions(results, stage) for stage in ("validation", "test")]
    forecast = [pd.read_csv(results / f"blend_{kind}.csv.gz").set_index(KEY).sort_index()
                for kind in ("validation", "test")]
    val_csv, test_csv = forecast
    metrics = pd.read_csv(results / "model_scores.csv").set_index(["group", "model"], verify_integrity=True)
    by_seed = pd.read_csv(results / "by_seed.csv").set_index(["group", "model", "seed"], verify_integrity=True)
    comparison = pd.read_csv(results / "comparison.csv").set_index("group", verify_integrity=True)
    assert set(comparison.index) == set(GROUPS)
    # Minima transcribed from the eight model/view columns of Peng (2026), Table 10, multiplied by 100.
    # https://doi.org/10.3390/en19204805
    paper = dict(zip(GROUPS, (("GBDT history", .830), ("TabPFN raw", .780), ("GBDT raw", .841),
                              ("GBDT srl", 1.177), ("TabPFN raw", .607), ("TabPFN history", .926)), strict=True))
    released = pd.read_csv(PROCESSED_RESULTS / "peng_online_selection/comparison.csv").set_index("group")
    for group in GROUPS:
        assert comparison.at[group, "paper_model"] == paper[group][0]
        assert np.isclose(comparison.at[group, "paper_rmse_pp"], paper[group][1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(comparison.loc[group, ["release_rmse_pp", "release_mape_pct"]].to_numpy(float),
            released.loc[group, ["test_selected_rmse_pp", "test_selected_mape_pct"]].to_numpy(float), rtol=0, atol=1e-12)
        v, t = dev.xs(group, drop_level=False), test.xs(group, drop_level=False)
        names = dev.columns.drop(["target", "fold"])
        methods = plan["groups"][group]
        for model, weights in ({n: {n: 1.} for n in names} | methods).items():
            w = np.asarray(list(weights.values()))
            assert w.size <= 5 and (w > 0).all() and np.isclose(np.sum(w), 1.) and np.allclose(100*w, (100*w).round())
            deployed = set(weights)
            if deployed & {"filter_data", "filter_physics", "filter_recovery"}:
                deployed.add("filter_catboost")
            if "neural_exposure" in deployed:
                deployed.add("exposure_damage")
            assert len(deployed) <= 5
            val_pred = v[list(weights)].to_numpy() @ w
            if model in methods:
                np.testing.assert_allclose(val_csv.loc[v.index, model], val_pred, rtol=0, atol=1e-12)
            val_stats = score_array(rows.loc[v.index, "target"], val_pred, macro=False)
            seed_stats = []
            for seed in range(5):
                pred = t[[f"{name}__s{seed}" for name in weights]].to_numpy() @ w
                if model in methods:
                    np.testing.assert_allclose(test_csv.loc[t.index, f"{model}__s{seed}"], pred, rtol=0, atol=1e-12)
                score = score_array(rows.loc[t.index, "target"], pred, macro=True)
                np.testing.assert_allclose(score, by_seed.loc[(group, model, seed), ["rmse_pp", "mape_pct"]],
                                           rtol=0, atol=1e-8)
                seed_stats.append(score)
            test_stats = np.median(seed_stats, axis=0)
            np.testing.assert_allclose(np.r_[val_stats, test_stats], metrics.loc[(group, model),
                ["val_rmse_pp", "val_mape_pct", "test_rmse_pp", "test_mape_pct"]], rtol=0, atol=1e-8)
            if model in methods:
                prefix = {"mixed": "test", "control": "no_physics"}.get(model, model)
                np.testing.assert_allclose(test_stats, comparison.loc[group,
                    [f"{prefix}_rmse_pp", f"{prefix}_mape_pct"]].to_numpy(float), rtol=0, atol=1e-8)
                if model == "mixed":
                    np.testing.assert_allclose(val_stats, comparison.loc[group,
                        ["val_rmse_pp", "val_mape_pct"]].to_numpy(float), rtol=0, atol=1e-8)
                    baseline = released.loc[group, ["val_selected_rmse_pp", "val_selected_mape_pct"]].to_numpy(float)
                    passes = np.all(val_stats <= baseline) and np.any(val_stats < baseline)
                    choice = "mixed" if passes else "release"
                    assert plan["deployment"][group] == comparison.at[group, "deployment_choice"] == choice
                    if not passes:
                        test_stats = released.loc[group, ["test_selected_rmse_pp", "test_selected_mape_pct"]].to_numpy(float)
                    np.testing.assert_allclose(test_stats, comparison.loc[group,
                        ["deployment_rmse_pp", "deployment_mape_pct"]].to_numpy(float), rtol=0, atol=1e-8)
    print(f"Verified {len(by_seed)} pairs of test metrics against per-cycle predictions.")


def main():
    if not __debug__:
        raise RuntimeError("Run this audit without Python's -O flag")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--partial", action="store_true", help="Check all available component files before final scoring")
    args = parser.parse_args()
    rows = original_rows(args.artifacts)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        challenge_reader(args.artifacts, rows)
    print("Matched 17,559 development and 5,587 held-out rows. Verified training bounds and causal prefixes.")
    check_families(args.results, rows, partial=args.partial)
    verify_stopping(args.results, rows)
    if not args.partial or (args.results / "weights.json").is_file():
        with threadpool_limits(limits=1):
            plan = verify_selector(args.results)
            if not args.partial:
                rescore(args.results, rows, plan)


if __name__ == "__main__":
    main()
