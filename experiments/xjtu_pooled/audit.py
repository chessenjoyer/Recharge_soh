"""Verify the frozen XJTU test predictions against Peng's roster and the original CSVs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


GROUPS = {f"XJTU-{name}" for name in ("2C", "3C", "R2.5", "R3", "RW", "satellite")}
KEY = ["group", "cell", "original_row"]
SENSORS = [
    "voltage mean", "voltage std", "voltage kurtosis", "voltage skewness",
    "CC Q", "CC charge time", "voltage slope", "voltage entropy",
    "current mean", "current std", "current kurtosis", "current skewness",
    "CV Q", "CV charge time", "current slope", "current entropy",
]


def original_targets(artifacts):
    sources = artifacts / "article_sources"
    records = sources / "peng_srl_soh/results/battery/bexp60_strict_tabpfn_cpu.jsonl"
    csv_dir = sources / "wang_pinn4soh_full/data/XJTU data"
    frames, seen, known_cells = [], set(), set()
    with records.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            group = row["unit"]
            if group not in GROUPS or row["view"] != "raw" or row["seed"] != 0:
                continue
            if row["reader"] != "strict_online" or group in seen:
                raise ValueError(f"{group}: unexpected published protocol or duplicate roster")
            seen.add(group)
            source_and_test = set(row["rows_kept"])
            if known_cells & source_and_test or not set(row["per_cell"]) <= source_and_test:
                raise ValueError(f"{group}: inconsistent battery IDs across regimes")
            known_cells.update(source_and_test)
            total = 0
            for cell in row["per_cell"]:
                raw = pd.read_csv(csv_dir / f"{cell}.csv", usecols=[*SENSORS, "capacity"])
                indices = np.flatnonzero(np.isfinite(raw[SENSORS].to_numpy()).all(axis=1))
                if len(indices) != row["rows_kept"][cell] or indices[0] != row["first_record_index"][cell]:
                    raise ValueError(f"{cell}: sensor mask differs from published record")
                total += len(indices)
                frames.append(pd.DataFrame({"group": group, "cell": cell, "original_row": indices,
                                            "target": raw.capacity.to_numpy()[indices] / 2.0}))
            if total != row["n_test_rows"] or len(row["per_cell"]) != row["n_test_cells"]:
                raise ValueError(f"{group}: inconsistent test counts in published roster")
    if seen != GROUPS:
        raise ValueError(f"Missing test rosters: {sorted(GROUPS - seen)}")
    return pd.concat(frames, ignore_index=True)


def compare(targets, reference):
    expected = reference.set_index(KEY, verify_integrity=True).target.sort_index()
    actual = targets.set_index(KEY, verify_integrity=True).target.sort_index()
    missing, extra = expected.index.difference(actual.index), actual.index.difference(expected.index)
    if len(missing) or len(extra):
        raise ValueError(f"Different test keys: missing={len(missing)}, extra={len(extra)}; "
                         f"examples={list(missing[:3])}, {list(extra[:3])}")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7, equal_nan=False)
    return float((actual - expected).abs().max())


def compare_errors(table, path):
    """Recompute every seed score from individual predictions with equal cell weights."""
    truth = table.target.to_numpy()
    group, cell = table.group, table.cell
    records = []
    for column in table.columns.drop([*KEY, "target"]):
        mode, model, seed = column.rsplit("__", 2)
        values = table[column].to_numpy()
        if not np.isfinite(values).all() or not seed.startswith("s"):
            raise ValueError(f"Invalid forecast column: {column}")
        error = values - truth
        parts = pd.DataFrame({"sq": error ** 2, "rel": abs(error) / truth})
        per_cell = parts.groupby([group, cell]).mean()
        per_cell["rmse_pp"] = 100 * np.sqrt(per_cell.sq)
        per_cell["mape_pct"] = 100 * per_cell.rel
        mean = per_cell.groupby(level="group")[["rmse_pp", "mape_pct"]].mean().reset_index()
        records.append(mean.assign(mode=mode, model=model, seed=int(seed[1:])))
    keys, metrics = ["group", "mode", "model", "seed"], ["rmse_pp", "mape_pct"]
    actual = pd.concat(records).set_index(keys, verify_integrity=True)[metrics].sort_index()
    saved = pd.read_csv(path).set_index(keys, verify_integrity=True)[metrics].sort_index()
    pd.testing.assert_index_equal(actual.index, saved.index)
    if set(actual.index.get_level_values("seed")) != set(range(5)):
        raise ValueError("Expected five test refits, seeds 0 to 4")
    if not actual.groupby(level=["group", "mode", "model"]).size().eq(5).all():
        raise ValueError("Missing test refit for a group or model")
    np.testing.assert_allclose(actual, saved, atol=1e-8, rtol=0)
    return len(actual), np.abs(actual.to_numpy() - saved.to_numpy()).max()


def audit(artifacts, predictions):
    reference = original_targets(artifacts)
    table = pd.read_csv(predictions)
    delta = compare(table, reference)
    print(reference.groupby("group").agg(cells=("cell", "nunique"), cycles=("target", "size")).to_string())
    print(f"Matched {len(reference)} test cycles, {reference.cell.nunique()} cells. "
          f"Maximum target difference vs original CSVs: {delta:.12g} SoH.")
    cache = artifacts / "soh_peng_full_20261201"
    if cache.exists():
        archived = []
        for group in sorted(GROUPS):
            scores = pd.read_csv(cache / group / "test_predictions.csv.gz",
                                 usecols=["seed", "cell", "original_row", "target"])
            archived.append(scores.loc[scores.seed == 0].assign(group=group))
        delta = compare(table, pd.concat(archived, ignore_index=True))
        print(f"Maximum target difference vs archived ReCharge test: {delta:.12g} SoH.")
    scores = predictions.parent / "test_by_seed.csv"
    if scores.is_file() and "separate__ridge__s0" in table:
        count, delta = compare_errors(table, scores)
        print(f"Compared {count} RMSE / MAPE pairs from raw forecasts. Maximum error difference: {delta:.12g}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    audit(args.artifacts, args.predictions)
