"""Compare online SoH candidates to the frozen Peng ensemble on identical battery cycles."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.metrics import summarize
from soh.constants import PROCESSED_RESULTS
from soh.peng.challengers import new_predictions
from soh.peng.history import KEY, segments_for, smoothed
from soh.peng.run_data import load_groups

MODEL = "pls_linear_tree"
CANDIDATES = (MODEL, "pls_matern", "svr_raw", "svr_first", "svr_median5")


def prediction(frame, plan, segments):
    raw = sum(frame[name].to_numpy() * weight for name, weight in plan["weights"].items())
    return smoothed(raw, segments, plan["span"])


def battery_metrics(errors, truth, segments):
    """Average RMSE and MAPE across batteries, giving each battery equal weight."""
    rmse, mape = [], []
    for rows in segments:
        local = errors[rows]
        rmse.append(np.sqrt(np.mean(local ** 2, axis=0)))
        mape.append(np.mean(abs(local) / truth[rows, None], axis=0))
    return 100 * np.mean(rmse, axis=0), 100 * np.mean(mape, axis=0)


def select(frame, baseline, candidate_name=MODEL):
    """Replace the baseline only if both out-of-fold errors fall."""
    y = frame.target.to_numpy()
    segments = segments_for(*(frame.index.get_level_values(k).to_numpy() for k in KEY))
    ref = prediction(frame, baseline, segments)
    ref_rmse, ref_mape = battery_metrics((ref - y)[:, None], y, segments)
    if not ref_rmse[0] or not ref_mape[0]:
        return baseline, []
    kept = dict(baseline["weights"])
    heads = sum(2 if name.startswith("tabm_") else 1 for name in kept)
    if heads > 5:
        raise ValueError("Incumbent exceeds five model heads")
    if heads == 5:
        del kept[min(kept, key=kept.get)]
    total = sum(kept.values())
    kept = {name: w / total for name, w in kept.items()}
    background = prediction(frame, {"weights": kept, "span": baseline["span"]}, segments)
    candidate = smoothed(frame[candidate_name].to_numpy(), segments, baseline["span"])
    weights = np.arange(1, 101) / 100
    best, cost = baseline, 1.0
    grid = [{"weight": 0., "rmse_pp": ref_rmse[0], "mape_pct": ref_mape[0]}]
    for chunk in np.array_split(weights, 10):
        error = (background - y)[:, None] + (candidate - background)[:, None] * chunk
        rmse, mape = battery_metrics(error, y, segments)
        for w, r, m in zip(chunk, rmse, mape, strict=True):
            grid.append({"weight": w, "rmse_pp": r, "mape_pct": m})
            objective = (r / ref_rmse[0] + m / ref_mape[0]) / 2
            if r < ref_rmse[0] and m < ref_mape[0] and objective < cost:
                mixture = {k: v * (1 - w) for k, v in kept.items() if w < 1}
                best = {"weights": {**mixture, candidate_name: float(w)}, "span": baseline["span"]}
                cost = objective
    return best, grid


def score_group(group, arms, candidate_name, use_saved_baseline):
    records, batteries = [], []
    names = [*arms["baseline"]["weights"], candidate_name]
    for seed, frame, saved_baseline in group.test_frames(names, new_predictions):
        cells, rows = (frame.index.get_level_values(k).to_numpy() for k in KEY)
        segments = segments_for(cells, rows)
        methods = {k: prediction(frame, v, segments) for k, v in arms.items()}
        if use_saved_baseline:
            # Archived blends were computed before neural predictions were serialized to CSV.
            original = saved_baseline.to_numpy()
            np.testing.assert_allclose(methods["baseline"], original, rtol=0, atol=2e-7)
            methods["baseline"] = original
            if arms["selected"] == arms["baseline"]:
                methods["selected"] = original
        methods[candidate_name] = frame[candidate_name].to_numpy()
        for model, pred in methods.items():
            metrics, per_cell = summarize(cells, frame.target.to_numpy(), pred)
            batteries.append(per_cell.assign(group=group.name, seed=seed, model=model))
            records.append({"group": group.name, "seed": seed, "model": model, **metrics})
    return records, pd.concat(batteries, ignore_index=True)


def run(artifacts, out, run_dir, candidate_name):
    out.mkdir(exist_ok=True, parents=True)
    previous = json.loads((PROCESSED_RESULTS / "peng_online_ablation/validation_lock.json").read_bytes())
    groups = list(load_groups(artifacts, run_dir=run_dir))
    plans, validation = {}, []
    for group in groups:
        base = previous[group.name]["selected"] if group.name in previous else {
            "weights": group.original["weights"], "span": 1}
        baseline = {k: base[k] for k in ("weights", "span")}
        names = [*baseline["weights"], candidate_name]
        valid = group.validation_frame(names, new_predictions)
        selected, grid = select(valid, baseline, candidate_name)
        plans[group.name] = {"baseline": baseline, "selected": selected}
        validation.extend({"group": group.name, **row} for row in grid)
        print("OOF", group.name, selected["weights"].get(candidate_name, 0.), flush=True)

    lock = out / "selection.json"
    if lock.exists() and json.loads(lock.read_bytes()) != plans:
        raise ValueError("Validation selection differs from existing lock")
    lock.write_text(json.dumps(plans, indent=2), encoding="utf8")
    pd.DataFrame(validation).to_csv(out / "validation.csv", index=False)
    records, batteries = [], []
    for group in groups:
        scores, cells = score_group(group, plans[group.name], candidate_name, group.name not in previous)
        records.extend(scores)
        batteries.append(cells)
        print("TEST", group.name, flush=True)
    pd.concat(batteries, ignore_index=True).to_csv(out / "test_by_cell.csv", index=False)
    data = pd.DataFrame(records)
    cols = ["macro_rmse_pp", "macro_mape_pct"]
    counts = data.groupby(["group", "model"]).seed.nunique()
    if len(groups) != 11 or len(counts) != 33 or not counts.eq(5).all():
        raise ValueError("Incomplete Peng evaluation")
    data.to_csv(out / "test_by_seed.csv", index=False)
    summary = data.groupby(["group", "model"])[cols].median().unstack("model")
    reference = pd.read_csv(PROCESSED_RESULTS / "peng_online_ablation/all_groups.csv").set_index("group").loc[summary.index]
    if run_dir is None:
        np.testing.assert_allclose(summary.xs("baseline", axis=1, level="model"),
                                   reference[["round2_rmse", "round2_mape"]], rtol=0, atol=1e-7)
    summary.columns = [f"{model}_{metric}" for metric, model in summary.columns]
    summary["paper_rmse_pp"] = reference.author_paper_rmse
    summary["weight"] = [plans[k]["selected"]["weights"].get(candidate_name, 0.) for k in summary.index]
    summary.to_csv(out / "summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path, help="Directory with new peng, tabm and peng_neural fits")
    parser.add_argument("--model", choices=CANDIDATES, default=MODEL)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.artifacts, args.output, args.run_dir, args.model)
