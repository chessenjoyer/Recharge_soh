"""Select on battery-held-out predictions, lock all five groups, then score the public test."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.peng.challengers import FOLLOWUP_GROUPS as GROUPS, new_predictions
from soh.peng.history import KEY, segments_for, smoothed
from soh.metrics import summarize
from soh.constants import PROCESSED_RESULTS
from soh.peng.run_data import load_groups



NEW = ["gbdt_raw", "gbdt_srl", "gbdt_history", "extra_history", "local_pls4", "local_pls8"]


def selection(frame, old, names):
    spans = [1, 8, 24]
    seg = segments_for(frame.cell.to_numpy(), frame.original_row.to_numpy())
    target = frame.target.to_numpy()
    best, trials = None, []
    for span in spans:
        errors = np.column_stack([smoothed(frame[k].to_numpy(), seg, span)-target for k in names])
        gram = np.stack([errors[s].T @ errors[s] / len(errors[s]) for s in seg])
        def scores(weights):
            return 100*np.sqrt(np.maximum(np.einsum("wi,cij,wj->wc", weights, gram, weights), 0)).mean(axis=1)
        eye = np.eye(len(names))
        old_w = np.array([old.get(k, 0.) for k in names])
        def consider(w, label):
            nonlocal best
            cost = float(scores(w[None, :])[0])
            trials.append({"span": span, "strategy": label, "oof_rmse": cost})
            if best is None or cost < best["oof_rmse"] - 1e-10:
                best = dict(oof_rmse=cost, span=span, weights={k:float(v) for k,v in zip(names,w) if v>0})
        consider(old_w, "previous weights")
        w = eye[np.argmin(scores(eye))]
        consider(w, "best single")
        for _ in range(4):
            # Heads of TabM each count towards the five-component budget.
            active = sum((2 if k.startswith("tabm_") else 1) for k,v in zip(names,w) if v>0)
            options = []
            for j,k in enumerate(names):
                if w[j] or active + (2 if k.startswith("tabm_") else 1) > 5:
                    continue
                t = np.arange(1,100)[:,None]/100
                options.append((1-t)*w+t*eye[j])
            if not options:
                break
            opts = np.vstack(options)
            loss = scores(opts)
            j = np.argmin(loss)
            if loss[j] >= scores(w[None,:])[0] - 1e-10:
                break
            w = opts[j]
            consider(w, "forward blend")
    return best, trials


def write_comparison(output):
    release = pd.read_csv(PROCESSED_RESULTS / "online_neural_blends/comparisons.csv")
    reference = release.loc[release.protocol == "Peng · online"].set_index("group", verify_integrity=True)
    seeds = pd.read_csv(output / "test_by_seed.csv")
    if seeds.duplicated(["group", "seed", "method"]).any() or set(seeds.group) != set(GROUPS):
        raise ValueError("Unexpected test trace")
    summary = reference[["author_paper_rmse", "our_rmse", "our_mape"]].rename(
        columns={"our_rmse": "prior_rmse", "our_mape": "prior_mape"}).copy()
    summary["new_rmse"] = summary.prior_rmse
    summary["new_mape"] = summary.prior_mape
    for group in GROUPS:
        methods = seeds.loc[seeds.group == group]
        for method, names in (("previous", ["prior_rmse", "prior_mape"]),
                              ("validation_selected", ["new_rmse", "new_mape"])):
            data = methods.loc[methods.method == method]
            if set(data.seed) != set(range(5)) or (data.scored_rows != reference.at[group, "rows"]).any():
                raise ValueError(f"Test coverage mismatch for {group}")
            scores = data[["macro_rmse_pp", "macro_mape_pct"]].median().to_numpy()
            if method == "previous":
                np.testing.assert_allclose(summary.loc[group, names], scores, rtol=0, atol=1e-7)
            else:
                summary.loc[group, names] = scores
    summary["selection_run"] = summary.index.isin(GROUPS)
    summary.to_csv(output / "all_groups.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    root, output = args.artifacts, args.output
    output.mkdir(parents=True, exist_ok=True)
    groups = list(load_groups(root, GROUPS))
    plans, log = {}, []
    for group in groups:
        print("Validation", group.name, flush=True)
        weights = group.original["weights"]
        pool = list(dict.fromkeys([*weights, "tabpfn_raw", "tabpfn_history", *NEW]))
        frame = group.validation_frame(pool, new_predictions)
        plans[group.name], trials = selection(frame.reset_index(), weights, pool)
        log.extend(dict(group=group.name, **row) for row in trials)
    lock = output/"validation_selection.json"
    if lock.exists() and json.loads(lock.read_bytes()) != plans:
        raise ValueError("Validation plans differ from existing lock")
    lock.write_text(json.dumps(plans,indent=2),encoding="utf8")
    pd.DataFrame(log).to_csv(output/"validation.csv",index=False)
    results = []
    for group in groups:
        print("Locked test", group.name, flush=True)
        plan = plans[group.name]
        weights = group.original["weights"]
        needed = set(weights) | set(plan["weights"])
        for seed, frame, reference in group.test_frames(needed, new_predictions):
            ids, rows = (frame.index.get_level_values(k).to_numpy() for k in KEY)
            segments = segments_for(ids, rows)
            prev = sum(w * frame[k].to_numpy() for k, w in weights.items())
            np.testing.assert_allclose(prev, reference, atol=2e-8, rtol=0)
            raw = sum(w * frame[k].to_numpy() for k, w in plan["weights"].items())
            selected = smoothed(raw, segments, plan["span"])
            for method, values in (("previous", prev), ("validation_selected", selected)):
                metrics, _ = summarize(ids, frame.target.to_numpy(), values)
                results.append(dict(group=group.name, seed=seed, method=method, **metrics))
    pd.DataFrame(results).to_csv(output/"test_by_seed.csv",index=False)
    write_comparison(output)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
