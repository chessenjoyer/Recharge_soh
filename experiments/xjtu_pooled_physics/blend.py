"""Fit pooled XJTU ensembles on out-of-fold predictions, then score the frozen weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.add_to_release import combined_forecasts
from experiments.xjtu_pooled.protocol import GROUPS, KEY
from soh.constants import MAX_ENSEMBLE_MODELS, PROCESSED_RESULTS
from soh.metrics import pooled_scores, summarize
from soh.peng.protocol import locked

OUT = Path(__file__).parent / "results"
PREVIOUS = OUT.parents[1] / "xjtu_pooled/results"
COMMON = ("catboost", "histgb", "ridge", "mlp", "tabpfn")
FILES = {
    "liu": ("liu_pikan_opt", "liu_pikan_medium", "liu_pinn_opt"),
    "small": ("liu_pikan_small",),
    "liu_pikan_paired": ("liu_pikan_paired",),
    "wang_pinn4soh": ("wang_pinn4soh",),
    "zhao_pgkan": ("zhao_pgkan",),
    "yohannes_pi_ekan": ("yohannes_pi_ekan",),
    "recharge": ("pi_rbf_trend", "rbf_trend", "sc_pinn_gru", "gru_no_physics",
                 "neural_exposure", "exposure_damage", "exposure_unconstrained", "exposure_without_recovery"),
    "filters": ("filter_catboost", "filter_data", "filter_physics", "filter_recovery"),
    "transformer": ("pi_transformer", "transformer_no_physics"),
}
CONTROLS = set(COMMON) | {"filter_catboost", "filter_data", "rbf_trend", "gru_no_physics",
                          "exposure_unconstrained", "transformer_no_physics"}
SEEDS = tuple(range(5))
SUITES = ("mixed", "control", "physics", "single", "shared")


def load_predictions(results, stage):
    if stage not in ("validation", "test"):
        raise ValueError(f"Unknown stage: {stage}")
    valid = stage == "validation"
    suffixes = [""] if valid else [f"__s{s}" for s in SEEDS]
    original = combined_forecasts(PREVIOUS, validation=valid)
    meta = ["target", "fold"] if valid else ["target"]
    table = original[meta].copy()
    blocks = [table, original[[f"pooled_tagged__{name}{s}" for name in COMMON for s in suffixes]]
              .rename(columns=lambda c: c.removeprefix("pooled_tagged__"))]
    for file, names in FILES.items():
        src = pd.read_csv(results / f"{file}_{stage}.csv.gz").set_index(KEY, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(src.index, table.index)
        np.testing.assert_allclose(src.target, table.target, atol=1e-9, rtol=0)
        if valid:
            np.testing.assert_array_equal(src.fold, table.fold)
        columns = [n + s for n in names for s in suffixes]
        if set(src.columns) - set(columns + meta):
            raise ValueError(f"Unregistered prediction in {file}")
        blocks.append(src[columns])
    joined = pd.concat(blocks, axis=1, verify_integrity=True)
    if len(joined) != (17559 if valid else 5587) or not np.isfinite(joined.to_numpy()).all():
        raise ValueError(f"Incomplete {stage} predictions")
    return joined


def heads(names):
    """Count inference components. Filter outputs share one CatBoost anchor."""
    deployed = set(names)
    if deployed & {"filter_data", "filter_physics", "filter_recovery"}:
        deployed.add("filter_catboost")
    # DamageNet contains its train-fitted linear damage law.
    if "neural_exposure" in deployed:
        deployed.add("exposure_damage")
    return len(deployed)


def predict(frame, weights, suffix=""):
    return sum(w * frame[n + suffix].to_numpy() for n, w in weights.items())


def validation_digest(frame):
    digest = hashlib.sha256(json.dumps([frame.index.names, list(frame.columns)]).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def best_weights(frame, names, ref, initial=None):
    """Minimize the larger of the two error ratios (RMSE and MAPE) in 1% weight steps."""
    y = frame.target.to_numpy()
    errors = {name: frame[name].to_numpy() - y for name in sorted(names)}

    def objective(err):
        rmse = np.sqrt(np.mean(err**2)) / ref[0]
        mape = np.mean(np.abs(err)/y) / ref[1]
        return max(rmse, mape)

    best_single = min(errors, key=lambda n: objective(errors[n]))
    weights = {best_single: 100}
    if initial is not None:
        weights = {n: round(100*w) for n, w in initial.items()}
    if sum(weights.values()) != 100:
        raise ValueError("Invalid initial weights")
    while True:
        error = sum(w/100 * errors[n] for n, w in weights.items())
        cost, next_weights = objective(error), weights
        for donor, available in weights.items():
            for other in errors:
                if other == donor:
                    continue
                partial_heads = heads(set(weights) | {other})
                full_heads = heads((set(weights) - {donor}) | {other})
                if full_heads > MAX_ENSEMBLE_MODELS:
                    continue
                direction = (errors[other] - errors[donor])/100

                def at(amount):
                    return objective(error + amount * direction)

                lo, hi = 0, available
                if partial_heads > MAX_ENSEMBLE_MODELS:
                    lo = hi
                # The maximum of the two error ratios is convex in the weight transferred.
                while lo < hi:
                    mid = (lo + hi)//2
                    if at(mid) <= at(mid + 1):
                        hi = mid
                    else:
                        lo = mid + 1
                score = at(lo)
                if lo and score < cost - 1e-10:
                    proposal = weights.copy()
                    proposal[donor] -= lo
                    proposal[other] = proposal.get(other, 0) + lo
                    cost, next_weights = score, {n: w for n, w in proposal.items() if w}
        if next_weights is weights:
            return {n: w/100 for n, w in weights.items()}
        weights = next_weights


def choices(frame):
    names = sorted(set(frame) - {"target", "fold"})
    ref = np.asarray(pooled_scores(frame.target, frame.catboost))/100

    def cost(weights):
        return max(np.array(pooled_scores(frame.target, predict(frame, weights))) / (100*ref))

    control = best_weights(frame, CONTROLS, ref)
    physics = best_weights(frame, set(names) - CONTROLS, ref)
    single = {min(names, key=lambda n: cost({n: 1.})): 1.}
    starts = [control, physics, single]
    mixed = min((best_weights(frame, names, ref, w) for w in starts), key=cost)
    return dict(control=control, physics=physics, single=single, mixed=mixed)


def select(results):
    dev = load_predictions(results, "validation")
    groups = {g: choices(dev.xs(g)) for g in GROUPS}
    shared = choices(dev)["mixed"]
    for methods in groups.values():
        methods["shared"] = shared
    val_columns = ["group", "val_selected_rmse_pp", "val_selected_mape_pct"]
    incumbent = pd.read_csv(PROCESSED_RESULTS / "peng_online_selection/comparison.csv",
                            usecols=val_columns).set_index("group")
    deployment = {}
    for group, methods in groups.items():
        validation = dev.xs(group)
        candidate = np.asarray(pooled_scores(validation.target, predict(validation, methods["mixed"])))
        old = incumbent.loc[group, val_columns[1:]].to_numpy(dtype=float)
        deployment[group] = "mixed" if (candidate <= old).all() and (candidate < old).any() else "release"
    return dict(groups=groups, deployment=deployment, validation_sha256=validation_digest(dev),
                validation_seed=42, test_seeds=list(SEEDS),
                scope="All base models pooled across six XJTU regimes. Per-regime weights except shared.",
                percent_step=1, max_components=MAX_ENSEMBLE_MODELS, controls=sorted(CONTROLS),
                physics=sorted(set(dev)-CONTROLS-{"target", "fold"}))


def remove_physics_component(group, dev, test, chosen, mixed):
    """Remove one physics model at a time and rescale the remaining weights to sum to one."""
    records = []
    for model, weight in chosen.items():
        if model in CONTROLS or weight == 1:
            continue
        remaining = {n: w/(1-weight) for n, w in chosen.items() if n != model}
        vr, vm = pooled_scores(dev.target, predict(dev, remaining))
        scores = []
        for seed in SEEDS:
            stats, _ = summarize(test.index.get_level_values("cell"), test.target.to_numpy(),
                                 predict(test, remaining, f"__s{seed}"))
            scores.append([stats["macro_rmse_pp"], stats["macro_mape_pct"]])
        tr, tm = np.median(scores, axis=0)
        records.append(dict(group=group, removed=model, weight=weight, val_delta_rmse_pp=vr-mixed["val_rmse_pp"],
                            val_delta_mape_pct=vm-mixed["val_mape_pct"], test_delta_rmse_pp=tr-mixed["test_rmse_pp"],
                            test_delta_mape_pct=tm-mixed["test_mape_pct"]))
    return records


def score(results, plan):
    dev = load_predictions(results, "validation")
    if validation_digest(dev) != plan["validation_sha256"]:
        raise ValueError("Validation inputs differ from the frozen plan")
    test = load_predictions(results, "test")
    previous = pd.read_csv(PROCESSED_RESULTS / "peng_online_selection/comparison.csv").set_index("group")
    names = plan["physics"] + plan["controls"]
    comparisons, rows, validation_rows, test_frames, dev_frames, cell_scores = [], [], [], [], [], []
    removals = []
    for g in GROUPS:
        a = dev.xs(g, drop_level=False)
        b = test.xs(g, drop_level=False)
        weights = plan["groups"][g]
        val_frame = a[["target", "fold"]].copy()
        test_frame = b[["target"]].copy()
        recipes = {**{n: {n: 1.} for n in names}, **weights}
        paper = previous.loc[g]
        summary = dict(group=g, paper_model=paper.paper_model, paper_rmse_pp=paper.paper_rmse_pp,
                       release_rmse_pp=paper.test_selected_rmse_pp, release_mape_pct=paper.test_selected_mape_pct)
        for name, recipe in recipes.items():
            if heads(recipe) > MAX_ENSEMBLE_MODELS or not np.isclose(sum(recipe.values()), 1):
                raise ValueError(f"Invalid weights: {name}")
            vp = predict(a, recipe)
            vr, vm = pooled_scores(a.target, vp)
            validation_rows.append(dict(group=g, model=name, rmse_pp=vr, mape_pct=vm))
            if name in SUITES:
                val_frame[name] = vp
            scores = []
            for seed in SEEDS:
                pred = predict(b, recipe, f"__s{seed}")
                stats, by_cell = summarize(b.index.get_level_values("cell"), b.target.to_numpy(), pred)
                r, m = stats["macro_rmse_pp"], stats["macro_mape_pct"]
                rows.append(dict(group=g, model=name, seed=seed, rmse_pp=r, mape_pct=m))
                scores.append([r, m])
                if name in SUITES:
                    test_frame[f"{name}__s{seed}"] = pred
                if name in SUITES or name == "liu_pikan_opt":
                    cell_scores.append(by_cell.assign(group=g, seed=seed, model=name))
            if name in SUITES:
                prefix = {"mixed": "test", "control": "no_physics"}.get(name, name)
                summary[prefix+"_rmse_pp"], summary[prefix+"_mape_pct"] = np.median(scores, axis=0)
                if name == "mixed":
                    summary.update(val_rmse_pp=vr, val_mape_pct=vm,
                                   components=heads(recipe), weights=json.dumps(recipe, sort_keys=True))
        choice = plan["deployment"][g]
        prefix = "test" if choice == "mixed" else "release"
        summary.update(deployment_choice=choice, deployment_rmse_pp=summary[prefix+"_rmse_pp"],
                       deployment_mape_pct=summary[prefix+"_mape_pct"])
        removals.extend(remove_physics_component(g, a, b, weights["mixed"], summary))
        comparisons.append(summary)
        test_frames.append(test_frame)
        dev_frames.append(val_frame)
    by_seed = pd.DataFrame(rows)
    by_seed.to_csv(results / "by_seed.csv", index=False)
    pd.concat(cell_scores, ignore_index=True).to_csv(results / "by_cell.csv", index=False)
    median = by_seed.groupby(["group", "model"])[["rmse_pp", "mape_pct"]].median().add_prefix("test_")
    validation = pd.DataFrame(validation_rows).set_index(["group", "model"]).add_prefix("val_")
    validation.join(median, validate="one_to_one").to_csv(results / "model_scores.csv")
    pd.DataFrame(comparisons).to_csv(results / "comparison.csv", index=False)
    pd.DataFrame(removals).to_csv(results / "remove_one.csv", index=False)
    for kind, frames in (("validation", dev_frames), ("test", test_frames)):
        pd.concat(frames, verify_integrity=True).sort_index().to_csv(results / f"blend_{kind}.csv.gz",
                                                        compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "score"), required=True)
    parser.add_argument("--results", type=Path, default=OUT)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "select":
            locked(args.results / "weights.json", select(args.results))
        else:
            score(args.results, json.loads((args.results / "weights.json").read_bytes()))
