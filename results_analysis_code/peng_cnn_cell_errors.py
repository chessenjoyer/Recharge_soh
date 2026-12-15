"""Diagnose the frozen XJTU CNN blends on matching batteries and charge records."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from benchmarks.peng_cnn_blend import CNN, add_cnn
from results_analysis_code.peng_cnn_weight_sensitivity import weight_sensitivity
from soh.blend_selection import mix
from soh.constants import PROCESSED_RESULTS
from soh.metrics import pool_error_summaries, summarize
from soh.peng.charge_reference import CurrentEnsemble, postprocess
from soh.peng.run_data import load_groups


GROUPS = ("XJTU-3C", "XJTU-satellite")
METRICS = ["rmse_pp", "mape_pct", "bias_pp"]


def diagnose(frame, current, plan):
    """Keep the other components' relative weights and the selected filter in the ablation."""
    weights = plan["weights"]
    heads = {k: w for k, w in weights.items() if k in CNN}
    rest = {k: w for k, w in weights.items() if k not in CNN}
    if not heads or not rest:
        raise ValueError("Both a positive CNN contribution and a non-CNN contribution are required")
    raw_mix = mix(frame, weights)
    filters = plan["postprocessing"]
    estimates = {
        "current": current,
        "selected": postprocess(raw_mix, frame, filters),
        "selected_no_cnn": postprocess(mix(frame, rest) / sum(rest.values()), frame, filters),
        "cnn_only": postprocess(mix(frame, heads) / sum(heads.values()), frame, filters),
        "selected_no_filter": raw_mix,
    }
    ids = frame.index.get_level_values("cell").to_numpy()
    truth = frame.target.to_numpy()
    # Thirds are descriptive only. No estimator has access to a cell's final record count.
    thirds = np.empty(len(frame), dtype=int)
    for cell in np.unique(ids):
        for third, part in enumerate(np.array_split(np.flatnonzero(ids == cell), 3)):
            thirds[part] = third
    records = []
    for phase, mask in [("all", np.ones(len(ids), bool)), ("early", thirds == 0),
                        ("middle", thirds == 1), ("late", thirds == 2)]:
        for model, p in estimates.items():
            _, scores = summarize(ids[mask], truth[mask], p[mask])
            error = pd.Series(100 * (p[mask] - truth[mask]), index=ids[mask])
            scores["bias_pp"] = scores.cell.map(error.groupby(level=0).mean())
            records.append(scores.assign(phase=phase, model=model))
    return pd.concat(records, ignore_index=True)


def run(artifacts, forecasts, out):
    plans = json.loads((PROCESSED_RESULTS / "peng_cnn_blend/plans.json").read_bytes())
    baseline = CurrentEnsemble()
    rows = []
    sensitivity = []
    for group in load_groups(artifacts, GROUPS):
        folder = forecasts / group.name
        plan = plans[group.name]["selected"]
        frame, current, incumbent = baseline.validation(group)
        paths = [folder / f"fold_{k}.npz" for k in range(len(group.folds))]
        frame = add_cnn(frame, paths, [f["valid"] for f in group.folds])
        sensitivity.append(weight_sensitivity(frame, current, incumbent, group.folds).assign(group=group.name))
        folds = {cell: i for i, f in enumerate(group.folds) for cell in f["valid"]}
        scores = diagnose(frame, current, plan)
        rows.append(scores.assign(group=group.name, split="validation", seed=0, fold=scores.cell.map(folds)))
        for seed, frame, current in baseline.test(group):
            frame = add_cnn(frame, [folder / f"test_{seed}.npz"], [group.roster["per_cell"]])
            scores = diagnose(frame, current, plan)
            rows.append(scores.assign(group=group.name, split="test", seed=seed, fold=-1))
    per_seed = pd.concat(rows, ignore_index=True)
    preserved = pd.read_csv(PROCESSED_RESULTS / "peng_cnn_blend/by_cell.csv").rename(columns={"method":"model"})
    ref = preserved[preserved.group.isin(GROUPS) & preserved.model.isin(["current","selected"])]
    obs = per_seed.query("split == 'test' and phase == 'all' and model in ['current','selected']")
    keys = ["group","seed","cell","model"]
    values = ["rows","rmse_pp","mape_pct"]
    pd.testing.assert_frame_equal(obs.set_index(keys)[values].sort_index(), ref.set_index(keys)[values].sort_index(),
                                  check_exact=False, atol=1e-10, rtol=0)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(sensitivity, ignore_index=True).to_csv(out/"weight_sensitivity.csv", index=False)
    by_cell = per_seed.groupby(["group","split","cell","fold","phase","model"])[["rows",*METRICS]].median()
    by_cell["rows"] = by_cell.rows.astype(int)
    by_cell.xs("all", level="phase").to_csv(out/"published_blend_cells.csv")
    valid = by_cell.xs(("all", "validation"), level=("phase", "split")).reset_index()
    pooled = valid.groupby(["group", "model"])[["rows", "rmse_pp", "mape_pct"]].apply(pool_error_summaries)
    pooled.astype({"rows": int}).to_csv(out/"published_validation_pooled.csv")
    tiers = by_cell.loc[by_cell.index.get_level_values("phase") != "all"]
    tiers.to_csv(out/"published_blend_thirds.csv")
    groups = per_seed.query("phase == 'all'").groupby(["group","split","seed","model"])[METRICS].mean()
    groups.groupby(["group","split","model"]).median().to_csv(out/"published_blend_groups.csv")
    plot_changes(by_cell.xs("all", level="phase").reset_index(), out/"errors_by_battery.png")


def plot_changes(scores, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scienceplots  # noqa: F401 - registers the science and no-latex styles

    with plt.style.context(["science", "no-latex"]):
        fig, axes = plt.subplots(2, 1, figsize=(7.8, 4.9), sharey=True, layout="constrained")
        for ax, group in zip(axes, GROUPS, strict=True):
            part = scores[scores.group == group].pivot(index=["split","cell"], columns="model", values="rmse_pp")
            delta = (part.selected - part.current).rename("delta").reset_index()
            delta["id"] = delta.cell.str.rsplit("-", n=1).str[-1].astype(int)
            delta = delta.sort_values(["split","id"], ascending=[False, True])
            val = delta.split == "validation"
            for mask, label, color in [(val, "Validation", "#26718a"), (~val, "Test", "#b25224")]:
                x = np.flatnonzero(mask.to_numpy())
                ax.bar(x, delta.loc[mask, "delta"], label=label, color=color, width=.7)
            ax.axhline(0, color="black", lw=.7)
            ax.axvline(val.sum()-.5, color="0.55", ls=":", lw=.8)
            ax.set(title=group, ylabel="RMSE change (pp)", xticks=np.arange(len(delta)), xticklabels=delta.id)
        axes[0].legend(loc="upper left", ncol=2)
        axes[-1].set_xlabel("Battery ID")
        fig.savefig(path, dpi=175)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS/"peng_cnn_stability")
    args = parser.parse_args()
    with threadpool_limits(2):
        run(args.artifacts.resolve(), args.forecasts.resolve(), args.output)
