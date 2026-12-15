"""Compare pooled and separate XJTU training by bootstrapping cells within regimes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_pooled.protocol import GROUPS, KEY, MODES
from soh.metrics import pooled_scores


METRICS = ("rmse_pp", "mape_pct")
RESULTS = Path(__file__).parent / "results"


def cell_errors(frame, models, seeds):
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any() or set(frame.group) != set(GROUPS):
        raise ValueError("Invalid group, cell or cycle keys")
    if frame.groupby("cell").group.nunique().max() != 1:
        raise ValueError("A battery belongs to more than one test group")
    rows = []
    for (group, cell), part in frame.groupby(["group", "cell"], sort=True):
        target = part.target.to_numpy()
        for mode in MODES:
            for model in models:
                for seed in seeds:
                    prediction = part[f"{mode}__{model}__s{seed}"].to_numpy()
                    rmse, mape = pooled_scores(target, prediction)
                    rows.append(dict(group=group, cell=cell, rows=len(part), mode=mode,
                                     model=model, seed=seed, rmse_pp=rmse, mape_pct=mape))
    return pd.DataFrame(rows)


def intervals(cells, comparison, draws=4000, seed=42):
    """Reuse each bootstrap sample across models, modes, seeds and metrics."""
    if draws < 100:
        raise ValueError("At least 100 bootstrap draws are required")
    rng = np.random.default_rng(seed)
    models = sorted(cells.model.unique())
    samples, group_cells = {}, {}
    for group in GROUPS:
        names = sorted(cells.loc[cells.group == group, "cell"].unique())
        if not names:
            raise ValueError(f"No test batteries: {group}")
        group_cells[group] = names
        random_ids = rng.integers(len(names), size=(draws, len(names)))
        # Row zero reproduces the reported score on the original test cells.
        samples[group] = np.vstack([np.arange(len(names)), random_ids])
    counts = sum(map(len, group_cells.values()))

    reference = comparison.set_index(["group", "mode", "model"], verify_integrity=True)
    records = []
    for model in models:
        for metric in METRICS:
            summed = {mode: np.zeros(draws + 1) for mode in MODES}
            for group in GROUPS:
                part = cells.loc[(cells.group == group) & (cells.model == model)]
                wide = part.pivot(index="cell", columns=["mode", "seed"], values=metric).loc[group_cells[group]]
                for mode in MODES:
                    table = wide[mode].to_numpy()
                    if not np.isfinite(table).all():
                        raise ValueError(f"Unpaired seed or battery: {group}/{model}/{mode}")
                    # First mean over cells per seed, then median over seeds.
                    scores = np.median(table[samples[group]].mean(axis=1), axis=1)
                    np.testing.assert_allclose(scores[0], reference.at[(group, mode, model), f"test_{metric}"],
                                               atol=2e-8, rtol=0)
                    summed[mode] += scores
            for mode in ("pooled_blind", "pooled_tagged"):
                difference = (summed[mode] - summed["separate"]) / len(GROUPS)
                low, high = np.quantile(difference[1:], [.025, .975])
                records.append(dict(model=model, mode=mode, reference="separate", metric=metric,
                                    difference=difference[0], lower_95=low, upper_95=high,
                                    groups=len(GROUPS), test_cells=counts, draws=draws, bootstrap_seed=seed))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--tabpfn", action="store_true", help="Use the separate TabPFN v3 experiment")
    args = parser.parse_args()
    folder = args.results
    plan = json.loads((folder / "plan.json").read_bytes())
    seeds = plan["test_seeds"]
    if seeds != list(range(5)):
        raise ValueError("Unexpected frozen seeds")
    if args.tabpfn:
        models = ["tabpfn"]
        forecasts = pd.read_csv(folder / "tabpfn_predictions.csv.gz").rename(columns={
            f"{mode}__s{s}": f"{mode}__tabpfn__s{s}" for mode in MODES for s in seeds
        })
        comparison = pd.read_csv(folder / "tabpfn_probe.csv").assign(model="tabpfn")
        prefix = "tabpfn_"
    else:
        models = [*sorted(plan["weights"]["separate"]), "blend"]
        if any(set(plan["weights"][mode]) != set(models[:-1]) for mode in MODES):
            raise ValueError("Unexpected frozen models")
        forecasts = pd.read_csv(folder / "test_predictions.csv.gz")
        comparison = pd.read_csv(folder / "comparison.csv")
        prefix = ""
    errors = cell_errors(forecasts, models, seeds)
    summary = intervals(errors, comparison)
    errors.to_csv(folder / f"{prefix}test_cells.csv", index=False)
    summary.to_csv(folder / f"{prefix}paired_intervals.csv", index=False)
    print(summary[summary.model.isin(["catboost", "blend", "tabpfn"])].to_string(index=False))


if __name__ == "__main__":
    main()
