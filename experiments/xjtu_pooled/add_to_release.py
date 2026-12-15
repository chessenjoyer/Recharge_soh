"""Test whether a pooled XJTU forecast adds information to the frozen Peng ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import GROUPS, KEY
from soh.constants import PROCESSED_RESULTS
from soh.metrics import pooled_scores, summarize
from soh.peng import conditional_blend, innovation_filter
from soh.peng.charge_reference import CurrentEnsemble
from soh.peng.cnn_forecasts import add_cnn
from soh.peng.observer_evaluation import signals
from soh.peng.run_data import load_groups


def released(frame, base, plan):
    args = signals(frame, base)
    if plan["method"] == "current":
        return args[0]
    if plan["method"] == "peng_conditional_blend":
        return conditional_blend.apply(*conditional_blend.forecasts(frame, base), plan["config"])
    if plan["method"] == "peng_innovation_filter":
        return innovation_filter.apply(*args, plan["config"])
    raise ValueError(f"Unknown released head: {plan['method']}")


def align(candidate, frame):
    if not frame.index.is_unique or not candidate.index.is_unique or set(frame.index) != set(candidate.index):
        raise ValueError("Cycle keys differ from the Peng reference")
    aligned = candidate.loc[frame.index]
    # Archived OOF exports round some labels to nine decimal places.
    np.testing.assert_allclose(frame.target, aligned.target, rtol=0, atol=1e-9)
    return aligned


def combined_forecasts(results, validation):
    kind = "validation" if validation else "test"
    frame = pd.read_csv(results / f"{kind}_predictions.csv.gz").set_index(KEY, verify_integrity=True).sort_index()
    filename = "tabpfn_validation_predictions.csv.gz" if validation else "tabpfn_predictions.csv.gz"
    tabpfn = pd.read_csv(results / filename).set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(frame.index, tabpfn.index)
    np.testing.assert_allclose(frame.target, tabpfn.target, rtol=0, atol=1e-9)
    if validation:
        np.testing.assert_array_equal(frame.fold, tabpfn.fold)
    for suffix in ([""] if validation else [f"__s{i}" for i in range(5)]):
        prediction = tabpfn["pooled_tagged" + suffix]
        if not np.isfinite(prediction).all():
            raise ValueError(f"Missing pooled TabPFN prediction in {filename}")
        frame["pooled_tagged__tabpfn" + suffix] = prediction
    return frame


def choose(y, current, extra, original_count, cap=None):
    ref = np.asarray(pooled_scores(y, current))
    best = (1., 0., "none", original_count, *ref)
    for name, (forecast, extra_count) in extra.items():
        for step in range(1, 21):
            weight = step / 20
            count = extra_count if step == 20 else original_count + extra_count
            if cap is not None and count > cap:
                continue
            err = np.asarray(pooled_scores(y, current + weight * (forecast - current)))
            objective = float(np.max(err / ref))
            if objective < best[0] - 1e-12 or (abs(objective-best[0]) <= 1e-12 and weight < best[1]):
                best = (objective, weight, name, count, *err)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    root = args.artifacts.resolve()
    curves = root / "peng_charge_articles_det/curves"
    directory = PROCESSED_RESULTS / "peng_online_selection"
    official = pd.read_csv(directory / "comparison.csv").set_index("group")
    by_seed = pd.read_csv(directory / "test_by_seed.csv").query("model == 'selected'").set_index(["group", "seed"])
    plans = json.loads((directory / "plans.json").read_bytes())
    base = json.loads((PROCESSED_RESULTS / "peng_cnn_blend/plans.json").read_bytes())
    pooled = json.loads((args.results / "plan.json").read_bytes())
    count = sum(w > 0 for w in pooled["weights"]["pooled_tagged"].values())
    oof = combined_forecasts(args.results, validation=True)
    tab_valid = pd.read_csv(args.results / "tabpfn_probe.csv",
                            usecols=["group", "mode", "val_rmse_pp", "val_mape_pct"])
    tab_valid = tab_valid.query("mode == 'pooled_tagged'").set_index("group", verify_integrity=True)
    baseline = CurrentEnsemble()
    choices, validation = {}, {}
    with threadpool_limits(limits=2):
        groups = list(load_groups(root, GROUPS))
        for g in groups:
            frame, _, _ = baseline.validation(g)
            paths = [curves / g.name / f"fold_{k}.npz" for k in range(len(g.folds))]
            frame = add_cnn(frame, paths, [f["valid"] for f in g.folds])
            aligned = align(oof.xs(g.name, level="group"), frame)
            for k, fold in enumerate(g.folds):
                if set(aligned[aligned.fold == k].index.get_level_values("cell")) != set(fold["valid"]):
                    raise ValueError("Validation fold differs from the incumbent")
            recipe = base[g.name]["selected"]
            current = released(frame, recipe, plans[g.name])
            y = frame.target.to_numpy()
            validation[g.name] = pooled_scores(y, current)
            np.testing.assert_allclose(validation[g.name], official.loc[g.name, ["val_selected_rmse_pp", "val_selected_mape_pct"]].to_numpy(float),
                                       rtol=0, atol=2e-6)
            extra = {m: (aligned[f"pooled_tagged__{m}"].to_numpy(), ct)
                     for m, ct in (("catboost", 1), ("blend", count), ("tabpfn", 1))}
            np.testing.assert_allclose(pooled_scores(y, extra["tabpfn"][0]),
                                       tab_valid.loc[g.name, ["val_rmse_pp", "val_mape_pct"]].to_numpy(float),
                                       rtol=0, atol=2e-6)
            for policy, cap in (("max_five", 5), ("diagnostic", None)):
                choices[g.name, policy] = choose(y, current, extra, recipe["model_count"], cap)
        # All six validation decisions are fixed before opening any test prediction file.
        test = combined_forecasts(args.results, validation=False)
        tab_test = pd.read_csv(args.results / "tabpfn_by_seed.csv").query("mode == 'pooled_tagged'")
        tab_test = tab_test.set_index(["group", "seed"], verify_integrity=True)
        records = []
        for g in groups:
            part = test.xs(g.name, level="group")
            for seed, frame, _ in baseline.test(g):
                frame = add_cnn(frame, [curves / g.name / f"test_{seed}.npz"], [g.roster["per_cell"]])
                aligned = align(part, frame)
                current = released(frame, base[g.name]["selected"], plans[g.name])
                cells = frame.index.get_level_values("cell")
                tab_score, _ = summarize(cells, frame.target.to_numpy(), aligned[f"pooled_tagged__tabpfn__s{seed}"])
                np.testing.assert_allclose([tab_score["macro_rmse_pp"], tab_score["macro_mape_pct"]],
                                           tab_test.loc[(g.name, seed), ["rmse_pp", "mape_pct"]].to_numpy(float),
                                           rtol=0, atol=2e-6)
                ref, _ = summarize(cells, frame.target.to_numpy(), current)
                np.testing.assert_allclose([ref["macro_rmse_pp"], ref["macro_mape_pct"]],
                                           by_seed.loc[(g.name, seed), ["rmse_pp", "mape_pct"]], rtol=0, atol=2e-6)
                for policy in ("max_five", "diagnostic"):
                    _, weight, model, _, _, _ = choices[g.name, policy]
                    new = current if not weight else current + weight * (aligned[f"pooled_tagged__{model}__s{seed}"].to_numpy() - current)
                    fresh, _ = summarize(cells, frame.target.to_numpy(), new)
                    records.append(dict(group=g.name, policy=policy, seed=seed,
                                        rmse=fresh["macro_rmse_pp"], mape=fresh["macro_mape_pct"],
                                        base_rmse=ref["macro_rmse_pp"], base_mape=ref["macro_mape_pct"]))
    table = pd.DataFrame(records)
    result = []
    for (group, policy), part in table.groupby(["group", "policy"], sort=False):
        if set(part.seed) != set(range(5)):
            raise ValueError("Incomplete test seeds")
        scores = part[["rmse", "mape", "base_rmse", "base_mape"]].median()
        np.testing.assert_allclose(scores[["base_rmse", "base_mape"]], official.loc[group, ["test_selected_rmse_pp", "test_selected_mape_pct"]].to_numpy(float), rtol=0, atol=2e-6)
        _, weight, model, heads, rmse, mape = choices[group, policy]
        result.append(dict(group=group, policy=policy, candidate=model, share=weight, model_count=heads,
                           val_current_rmse_pp=validation[group][0], val_current_mape_pct=validation[group][1],
                           val_rmse_pp=rmse, val_mape_pct=mape, test_current_rmse_pp=scores.base_rmse,
                           test_current_mape_pct=scores.base_mape, test_rmse_pp=scores.rmse, test_mape_pct=scores.mape))
    out = pd.DataFrame(result)
    out.to_csv(args.results / "release_blend_comparison.csv", index=False)
    print(out[["group", "policy", "candidate", "share", "model_count", "test_rmse_pp", "test_mape_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
