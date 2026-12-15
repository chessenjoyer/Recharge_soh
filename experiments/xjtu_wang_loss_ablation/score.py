"""Verify the frozen baseline, score paired forecasts and bootstrap whole batteries."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_capacity.evaluate import RESULTS as CAPACITY, load_variants
from experiments.xjtu_capacity.heldout import locked_recipe
from experiments.xjtu_pooled.protocol import GROUPS, KEY
from experiments.xjtu_pooled_physics.blend import OUT as PHYSICS, load_predictions
from experiments.xjtu_wang_loss_ablation.run import MODEL, PLAN_PATH, PLAN_SHA, RESULTS, plan_hash
from soh.metrics import pooled_scores


VARIANTS = ("data", "dynamics", "direction", "both")
METRICS = ["rmse_pp", "mape_pct"]
BOOTSTRAP_SEED, SAMPLES = 20261203, 10000


def read_indexed(path):
    return pd.read_csv(path, float_precision="round_trip").set_index(KEY, verify_integrity=True).sort_index()


def cycle_predictions(stage, out):
    plan = json.loads(PLAN_PATH.read_bytes())
    valid = stage == "oof"
    base = load_predictions(PHYSICS, "validation" if valid else "test")
    recipe = locked_recipe()
    assert plan["weights"] == recipe["weights"]
    variants = load_variants(CAPACITY, base) if valid else read_indexed(CAPACITY / "selected_components_test.csv.gz")
    pd.testing.assert_index_equal(base.index, variants.index)
    if not valid:
        selected = read_indexed(CAPACITY / "heldout_predictions.csv.gz")
        pd.testing.assert_index_equal(base.index, selected.index)
        np.testing.assert_allclose(base.target, selected.target, rtol=0, atol=1e-14)
    jobs = [(k, 42) for k in range(3)] if valid else [(None, s) for s in range(5)]
    parts = []
    ref = json.loads((PHYSICS / f"{MODEL}_protocol.json").read_bytes())["fits"]
    audit = []
    for fold, seed in jobs:
        prefix = f"oof_f{fold}" if valid else f"test_s{seed}"
        suffix = "" if valid else f"__s{seed}"
        key = base.index[base.fold == fold] if valid else base.index
        training = next(r for r in ref if r["seed"] == seed and r["fold"] == fold)
        other = np.zeros(len(key))
        for name, version in plan["fixed_variants"].items():
            if version == "baseline":
                pred = base.loc[key, name + suffix]
            else:
                pred = variants.loc[key, name + ("__" + version if valid else suffix)]
            other += plan["weights"][name] * pred.to_numpy()
        weight = plan["weights"][MODEL]
        archive_wang = base.loc[key, MODEL + suffix].to_numpy()
        archive_blend = other + weight * archive_wang
        if not valid:
            np.testing.assert_allclose(archive_blend, selected.loc[key, "selected" + suffix], atol=1e-12, rtol=0)
        block = base.loc[key, ["target"]].assign(fold=fold if valid else -1, seed=seed)
        pair_ids = None
        for variant in VARIANTS:
            stem = out / "fits" / f"{prefix}_{variant}"
            record = json.loads(stem.with_suffix(".json").read_bytes())
            prediction_file = stem.with_suffix(".csv.gz")
            if hashlib.sha256(prediction_file.read_bytes()).hexdigest() != record["prediction_csv_sha256"]:
                raise ValueError(f"Prediction digest mismatch: {prediction_file.name}")
            fit = read_indexed(prediction_file)
            pd.testing.assert_index_equal(key, fit.index)
            np.testing.assert_allclose(fit.target, block.target, rtol=0, atol=1e-12)
            assert record["plan_sha256"] == PLAN_SHA
            for name in ("source", "heldout", "inner_stop", "fold", "seed"):
                assert training[name] == record[name]
            this_pair = (record["inner_pairs_sha256"], record["refit_pairs_sha256"])
            if pair_ids is not None:
                assert pair_ids == this_pair
            pair_ids = this_pair
            block["wang_" + variant] = fit.prediction
            block["blend_" + variant] = other + weight * fit.prediction.to_numpy()
            row = {k: record[k] for k in ("seed", "variant", "best_epoch", "stopped_epoch", "inner_rmse_pp",
                                            "inner_pairs_sha256", "refit_pairs_sha256", "seconds")}
            row.update(stage=stage, fold=fold if valid else -1)
            if variant == "both":
                # The release CSV stores short decimal representations of float32 forecasts.
                np.testing.assert_array_equal(fit.prediction.to_numpy("float32"), archive_wang.astype("float32"))
                for name in ("best_epoch", "stopped_epoch"):
                    assert row[name] == training[name]
                np.testing.assert_allclose(row["inner_rmse_pp"], training["inner_rmse_pp"], rtol=0, atol=1e-10)
                row["archive_max_abs_wang_soh"] = np.abs(fit.prediction.to_numpy() - archive_wang).max()
                row["archive_max_abs_blend_soh"] = np.abs(block["blend_both"] - archive_blend).max()
            audit.append(row)
        parts.append(block)
    predictions = pd.concat(parts).reset_index()
    assert len(predictions) == (17559 if valid else 5587 * 5)
    assert predictions.cell.nunique() == (42 if valid else 13)
    assert not predictions.duplicated([*KEY, "seed"]).any()
    predictions.to_csv(out / f"predictions_{stage}.csv.gz", index=False,
                       compression={"method": "gzip", "mtime": 0}, float_format="%.17g")
    return predictions, audit


def bootstrap(paired):
    rows = []
    for keys, part in paired.groupby(["stage", "endpoint", "variant", "reference"], sort=False):
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        totals = np.zeros((SAMPLES, 2))
        diffs = ["delta_" + col for col in METRICS]
        for group in GROUPS:
            x = part[part.group == group].sort_values("cell")[diffs].to_numpy()
            ix = rng.integers(len(x), size=(SAMPLES, len(x)))
            totals += x[ix].sum(axis=1)
        replicates = totals / len(part)
        for j, metric in enumerate(METRICS):
            low, high = np.quantile(replicates[:, j], [.025, .975])
            delta = part[diffs[j]]
            rows.append(dict(zip(("stage", "endpoint", "variant", "reference"), keys)) | dict(
                metric=metric, cells=len(part), delta=float(delta.mean()), lo95=low, hi95=high,
                wins=int((delta < 0).sum()), ties=int((delta == 0).sum()), losses=int((delta > 0).sum())))
    return pd.DataFrame(rows)


def score(out=RESULTS):
    assert plan_hash() == PLAN_SHA
    cells, groups, records = [], [], []
    rosters = {}
    for stage in ("oof", "test"):
        frame, fits = cycle_predictions(stage, out)
        rosters[stage] = set(frame.cell)
        records.extend(fits)
        for (seed, fold, group, cell), rows in frame.groupby(["seed", "fold", "group", "cell"]):
            for endpoint, variant in itertools.product(("wang", "blend"), VARIANTS):
                rmse, mape = pooled_scores(rows.target, rows[endpoint + "_" + variant])
                cells.append(dict(stage=stage, seed=seed, fold=fold, group=group, cell=cell, endpoint=endpoint,
                                  variant=variant, cycles=len(rows), rmse_pp=rmse, mape_pct=mape))
        if stage == "oof":
            # Match selection by pooling all validation cycles within a regime.
            for group, rows in frame.groupby("group"):
                for endpoint, variant in itertools.product(("wang", "blend"), VARIANTS):
                    rmse, mape = pooled_scores(rows.target, rows[endpoint + "_" + variant])
                    groups.append(dict(stage=stage, group=group, endpoint=endpoint, variant=variant,
                                       rmse_pp=rmse, mape_pct=mape))
    assert rosters["oof"].isdisjoint(rosters["test"])
    fits = pd.DataFrame(records)
    fits.to_csv(out / "fit_audit.csv", index=False)
    cells = pd.DataFrame(cells)
    cells.to_csv(out / "by_cell.csv", index=False)
    cells[cells.stage == "oof"].groupby(["fold", "endpoint", "variant"])[METRICS].mean().to_csv(out / "fold_summary.csv")
    cell_keys = ["stage", "group", "cell", "endpoint"]
    cell_median = cells.groupby([*cell_keys, "variant"])[METRICS].median().reset_index()
    summary = cell_median.groupby(["stage", "endpoint", "variant"])[METRICS].mean().reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    # On the test set, average cells within each regime before taking the median across seeds.
    test_means = cells[cells.stage == "test"].groupby(["stage", "group", "endpoint", "variant", "seed"])[METRICS].mean()
    test_groups = test_means.groupby(level=["stage", "group", "endpoint", "variant"]).median().reset_index()
    by_group = pd.concat([pd.DataFrame(groups), test_groups], ignore_index=True)
    by_group.to_csv(out / "release_by_group.csv", index=False)
    by_group.groupby(["stage", "endpoint", "variant"])[METRICS].mean().to_csv(out / "release_summary.csv")
    for stage, name in (("oof", "selected_by_group"), ("test", "heldout_comparison")):
        actual = by_group.query("stage == @stage and endpoint == 'blend' and variant == 'both'").set_index("group")
        expected = pd.read_csv(CAPACITY / f"{name}.csv").set_index("group")
        for metric in METRICS:
            np.testing.assert_allclose(actual.loc[list(GROUPS), metric], expected.loc[list(GROUPS), "selected_" + metric],
                                       rtol=0, atol=2e-6)
    pairs = []
    for reference, variant in itertools.combinations(VARIANTS, 2):
        names = [*cell_keys, "seed", "fold"]
        a = cells[cells.variant == variant].set_index(names).sort_index()
        b = cells[cells.variant == reference].set_index(names).sort_index()
        pd.testing.assert_index_equal(a.index, b.index)
        delta = (a[METRICS] - b[METRICS]).rename(columns=lambda c: "delta_" + c)
        by_cell = delta.groupby(level=cell_keys).median().reset_index()
        pairs.append(by_cell.assign(variant=variant, reference=reference))
    paired = pd.concat(pairs, ignore_index=True)
    paired.to_csv(out / "paired_by_cell.csv", index=False)
    bootstrap(paired).to_csv(out / "paired_intervals.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS, help="Directory containing fits to verify and score")
    score(parser.parse_args().output)
