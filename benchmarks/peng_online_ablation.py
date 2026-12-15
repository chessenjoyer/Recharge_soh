"""Validation-only blend refinement and fixed 2 x 2 component ablation for Peng."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.peng.history import KEY, segments_for, smoothed
from soh.peng.challengers import FOLLOWUP_GROUPS as GROUPS, KERNEL_MODELS, new_predictions
from soh.metrics import summarize
from soh.constants import PROCESSED_RESULTS
from soh.peng.data import cell_rows, targets
from soh.peng.run_data import load_groups


PRIOR = PROCESSED_RESULTS / "peng_validation_challenger"
EXTRA = ("gbdt_raw", "gbdt_history", *KERNEL_MODELS)


def mix(frame, plan, seg):
    pred = sum(w * frame[k].to_numpy() for k, w in plan["weights"].items())
    return smoothed(pred, seg, plan["span"])


def ablation(prior, original):
    weights = prior["weights"].copy()
    w = weights.pop("local_pls8")
    background = {k: v / (1 - w) for k, v in weights.items()}
    return {f"{name}_span{span}": dict(weights=base, span=span)
            for name, base in (("original", original["weights"]), ("without_pls", background),
                               ("with_pls", prior["weights"])) for span in (1, 8)}


def weight_grid(names, anchors):
    """Replace or add one predictor, retaining the five-head budget."""
    candidates = []
    eye = np.eye(len(names))
    for anchor in anchors:
        base = np.array([anchor.get(k, 0.) for k in names])
        candidates.append(base[None, :])
        for j, name in enumerate(names):
            remaining = [i for i,w in enumerate(base) if w and i != j]
            remaining.sort(key=lambda i: -base[i])
            slots = 5 - (2 if name.startswith("tabm_") else 1)
            kept = np.zeros_like(base)
            for idx in remaining:
                cost = 2 if names[idx].startswith("tabm_") else 1
                if slots >= cost:
                    kept[idx] = base[idx]
                    slots -= cost
            if kept.sum():
                kept /= kept.sum()
                t = np.arange(101)[:, None] / 100
                candidates.append((1 - t) * kept + t * eye[j])
    return np.unique(np.round(np.vstack(candidates), 12), axis=0)


def choose(frame, original, prior):
    names = list(frame.columns.drop("target"))
    seg = segments_for(*[frame.index.get_level_values(k).to_numpy() for k in KEY])
    weights = weight_grid(names, [original["weights"], prior["weights"]])
    y = frame.target.to_numpy()
    ref_error = mix(frame, prior, seg) - y
    ref = np.array([100*np.sqrt(np.mean(ref_error[s]**2)) for s in seg])
    best = None
    for span in (1, 4, 8, 16):
        err = np.column_stack([smoothed(frame[k].to_numpy(), seg, span) - y for k in names])
        gram = np.stack([err[s].T @ err[s] / len(err[s]) for s in seg])
        cell_rmse = 100*np.sqrt(np.maximum(np.einsum("wi,cij,wj->wc", weights, gram, weights), 0))
        # Penalize uncertain paired gains over the previous validation winner.
        cost = cell_rmse.mean(axis=1) + (cell_rmse-ref).std(axis=1, ddof=1)/np.sqrt(len(seg))
        i = int(np.argmin(cost))
        if best is None or cost[i] < best["criterion"]:
            best = dict(span=span, weights={k:float(w) for k,w in zip(names,weights[i]) if w},
                        criterion=float(cost[i]), oof_rmse=float(cell_rmse[i].mean()))
    return best


def select_group(group, prior):
    names = list(dict.fromkeys([*prior["weights"], *group.original["weights"], group.tabm,
                                "tabpfn_raw", "tabpfn_history", *EXTRA]))
    frame = group.validation_frame(names, new_predictions)
    arms = ablation(prior, group.original) if group.name == "XJTU-2C" else {}
    arms.update(prior=prior, selected=choose(frame, group.original, prior))
    ids, rows = cell_rows(group.train)
    truth = targets(group.train, group.nominal)
    segments = segments_for(ids, rows)
    scores = []
    for name, arm in arms.items():
        metrics, _ = summarize(ids, truth, mix(frame, arm, segments))
        scores.append(dict(group=group.name, arm=name, **metrics))
    return arms, scores


def test_group(group, arms):
    needed = {component for arm in arms.values() for component in arm["weights"]}
    scores, batteries = [], []
    for seed, frame, _ in group.test_frames(needed, new_predictions):
        ids, rows = (frame.index.get_level_values(k).to_numpy() for k in KEY)
        segments = segments_for(ids, rows)
        for name, arm in arms.items():
            metrics, per_cell = summarize(ids, frame.target.to_numpy(), mix(frame, arm, segments))
            scores.append(dict(group=group.name, arm=name, seed=seed, **metrics))
            batteries.append(per_cell.assign(group=group.name, arm=name, seed=seed))
    return scores, batteries


def write_test_results(out, scores, batteries):
    data = pd.DataFrame(scores)
    prior = pd.read_csv(PRIOR/"test_by_seed.csv").query("method == 'validation_selected'")
    keys, cols = ["group","seed"], ["scored_rows","macro_rmse_pp","macro_mape_pct"]
    np.testing.assert_allclose(data.query("arm=='prior'").set_index(keys).sort_index()[cols],
                               prior.set_index(keys).sort_index()[cols],rtol=0,atol=1e-7)
    data.to_csv(out/"test_by_seed.csv",index=False)
    pd.concat(batteries,ignore_index=True).to_csv(out/"test_by_cell.csv",index=False)
    ref = pd.read_csv(PRIOR/"all_groups.csv").rename(columns={"new_rmse":"round1_rmse","new_mape":"round1_mape"})
    selected = data.loc[data.arm=="selected"].groupby("group")[cols[1:]].median()
    for metric, source_column in (("rmse", "macro_rmse_pp"), ("mape", "macro_mape_pct")):
        ref["round2_" + metric] = ref.group.map(selected[source_column]).fillna(ref["round1_" + metric])
    ref.to_csv(out / "all_groups.csv", index=False)



def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "validation_lock.json"
    groups = load_groups(args.artifacts, GROUPS)
    scores = []
    if args.stage == "select":
        previous = json.loads((PRIOR / "validation_selection.json").read_bytes())
        plans = {}
        for group in groups:
            print("Validation", group.name, flush=True)
            plans[group.name], group_scores = select_group(group, previous[group.name])
            scores.extend(group_scores)
        if lock.exists() and json.loads(lock.read_bytes()) != plans:
            raise ValueError("Selection differs from existing validation lock")
        lock.write_text(json.dumps(plans, indent=2), encoding="utf8")
        pd.DataFrame(scores).to_csv(out / "validation.csv", index=False)
    else:
        plans = json.loads(lock.read_bytes())
        batteries = []
        for group in groups:
            print("Locked test", group.name, flush=True)
            group_scores, per_cell = test_group(group, plans[group.name])
            scores.extend(group_scores)
            batteries.extend(per_cell)
        write_test_results(out, scores, batteries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select","test"])
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    with threadpool_limits(limits=2):
        run(parser.parse_args())
