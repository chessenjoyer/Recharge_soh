"""Rescore the Liu and Peng predictions on the same XJTU battery-cycle pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from soh.metrics import summarize
from soh.constants import (
    SOH_SEARCH_MODES,
    XJTU_PENG2026_BENCHMARK_SEEDS,
    XJTU_PENG2026_BENCHMARK_XJTU_BATCHES,
)


def compare(liu_path, peng_directory):
    liu = pd.read_csv(liu_path)
    liu = liu.loc[liu.dataset.eq("XJTU")].assign(cell=lambda frame: frame.cell.str.rsplit("/", n=1).str[-1].str.removesuffix(".csv"))
    rows = []
    keys = ["cell", "cycle"]
    for batch in XJTU_PENG2026_BENCHMARK_XJTU_BATCHES:
        left = liu.loc[liu.group.eq(batch), [*keys, "target", "raw", "recharge"]].set_index(keys, verify_integrity=True)
        peng = pd.read_csv(peng_directory / f"{batch}_raw_predictions.csv").rename(columns={"original_row": "cycle"})
        shared_keys = None
        for (model, seed), frame in peng.groupby(["model", "seed"], sort=False):
            right = frame.set_index(keys, verify_integrity=True)
            joined = left.join(right[["prediction", "target"]], how="inner", rsuffix="_peng")
            if set(left.index.get_level_values("cell")) != set(joined.index.get_level_values("cell")):
                raise ValueError(f"A Liu test battery has no matching cycles for {batch}")
            np.testing.assert_allclose(joined.target, joined.target_peng, atol=1e-7, rtol=0)
            if shared_keys is None:
                shared_keys = joined.index
                for name, column in (("Liu PIKAN checkpoint", "raw"), ("ReCharge Liu offline", "recharge")):
                    metric, _ = summarize(joined.index.get_level_values("cell").to_numpy(), joined.target.to_numpy(),
                                          joined[column].to_numpy())
                    rows.append(dict(batch=batch, model=name, seed="checkpoint", **metric))
            elif not joined.index.equals(shared_keys):
                raise ValueError(f"Peng variants differ in their overlapping cycles for {batch}")
            metric, _ = summarize(joined.index.get_level_values("cell").to_numpy(), joined.target.to_numpy(),
                                  joined.prediction.to_numpy())
            rows.append(dict(batch=batch, model=model, seed=str(seed), **metric))
        expected = {(model, seed) for model in ("TabPFN v3", "Peng HistGB", "ReCharge HistGB")
                    for seed in XJTU_PENG2026_BENCHMARK_SEEDS}
        if set(peng.groupby(["model", "seed"]).groups) != expected:
            raise ValueError(f"Unexpected models or seeds for {batch}")
    return pd.DataFrame(rows)


def compare_blends(liu_path, blend_root):
    source = pd.read_csv(liu_path)
    recipe = json.loads((blend_root / "run.json").read_bytes())
    if not recipe["blend"] or recipe["mode"] != "all":
        raise ValueError("Expected a run with --mode all --blend")
    planned = set(recipe["groups"])
    if not planned <= set(source.label):
        raise ValueError("Missing reference predictions for some blend groups")
    keys = ["cell", "cycle"]
    rows = []
    for group, case in source.groupby("label", sort=False):
        folder = blend_root / group
        if group not in planned:
            continue
        reference = case.set_index(keys, verify_integrity=True)
        cells, truth = reference.index.get_level_values("cell").to_numpy(), reference.target.to_numpy()
        for label, column in (("Liu PIKAN checkpoint", "raw"), ("ReCharge Liu offline", "recharge")):
            metrics, _ = summarize(cells, truth, reference[column].to_numpy())
            rows.append(dict(group=group, model=label, mode="offline", test_cells=len(set(cells)), **metrics))
        for mode in SOH_SEARCH_MODES:
            forecast = pd.read_csv(folder / mode / "blend_test_predictions.csv").set_index(keys, verify_integrity=True)
            same_rows = forecast.loc[reference.index]
            # Historical CSVs round normalized float32 labels. Score every model against the one reference target.
            np.testing.assert_allclose(same_rows.target, reference.target, atol=2.5e-7, rtol=0)
            metrics, _ = summarize(cells, truth, same_rows.prediction.to_numpy())
            rows.append(dict(group=group, model="ReCharge blend", mode=mode, test_cells=len(set(cells)), **metrics))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--liu", required=True, type=Path, help="liu_test_predictions.csv from benchmarks.replay")
    parser.add_argument("--peng", required=True, type=Path, help="Output of the matched Peng run")
    parser.add_argument("--peng-offline", type=Path, help="Optional matching Peng run with full-record inputs")
    parser.add_argument("--blends", type=Path, help="Optional three-mode blend run for comparison with Liu")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    result = compare(args.liu, args.peng)
    if args.peng_offline:
        columns = ["cell", "original_row", "target", "model", "seed"]
        for batch in XJTU_PENG2026_BENCHMARK_XJTU_BATCHES:
            name = f"{batch}_raw_predictions.csv"
            online = pd.read_csv(args.peng / name, usecols=columns)
            offline = pd.read_csv(args.peng_offline / name, usecols=columns)
            pd.testing.assert_frame_equal(online, offline)
        offline_result = compare(args.liu, args.peng_offline).assign(peng_mode="offline")
        result = pd.concat([result.assign(peng_mode="online"), offline_result], ignore_index=True)
    args.output.mkdir(parents=True, exist_ok=False)
    result.to_csv(args.output / "common_rows_by_seed.csv", index=False)
    dimensions = ["peng_mode"] if args.peng_offline else []
    summary = result.groupby([*dimensions, "batch", "model", "scored_rows"], as_index=False, sort=False)[
        ["macro_rmse_pp", "macro_mape_pct"]].median()
    summary.to_csv(args.output / "common_rows.csv", index=False)
    print(summary.round(4).to_string(index=False))
    if args.blends:
        blends = compare_blends(args.liu, args.blends)
        blends.to_csv(args.output / "liu_blends_common_rows.csv", index=False)
        print(blends.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
