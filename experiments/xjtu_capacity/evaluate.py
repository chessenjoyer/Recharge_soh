"""Compare XJTU model variants on validation folds with the original ensemble weights."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_pooled.protocol import GROUPS, KEY
from experiments.xjtu_pooled_physics.blend import OUT as ORIGINAL, load_predictions, predict, validation_digest
from soh.metrics import pooled_scores

RESULTS = Path(__file__).parent / "results"
PARTS = ("tabular", "sequence", "paper", "filters_tab")
METRICS = ("rmse_pp", "mape_pct")
MODELS_AND_VARIANTS = {
    ("ridge",): ("alpha0.1", "alpha1", "alpha100"),
    ("catboost",): ("depth7", "depth8"),
    ("histgb",): ("leaves31", "leaves63"),
    ("mlp",): ("width64", "width128"),
    ("exposure_damage", "exposure_unconstrained", "exposure_without_recovery", "gru_no_physics", "sc_pinn_gru"): ("wide", "full"),
    ("rbf_trend", "pi_rbf_trend"): ("wide", "full", "960centres"),
    ("pi_transformer", "transformer_no_physics"): ("wide", "full", "width72"),
    ("neural_exposure",): ("wide", "full", "hidden24"),
    ("liu_pikan_opt", "liu_pikan_medium", "liu_pikan_small", "liu_pinn_opt"): ("wide", "all_rows"),
    ("liu_pikan_paired", "wang_pinn4soh", "zhao_pgkan", "yohannes_pi_ekan"): ("wide", "rotating_pairs"),
    ("filter_catboost",): ("d7", "d9"),
    ("filter_data", "filter_physics", "filter_recovery"): ("40x24", "80x48"),
    ("tabpfn",): ("4096_ctx_e2", "all_ctx_e2", "2048_ctx_e4"),
}


def load_variants(directory, base):
    variants = []
    for family in PARTS:
        part = pd.read_csv(directory / f"{family}_validation.csv.gz").set_index(KEY, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(part.index, base.index)
        if "fold" in part:
            np.testing.assert_array_equal(part.pop("fold"), base.fold)
        if "target" in part:
            np.testing.assert_allclose(part.pop("target"), base.target, atol=1e-9, rtol=0)
        variants.append(part)
    result = pd.concat(variants, axis=1, verify_integrity=True)
    names = {column.split("__")[0] for column in result}
    expected = set(base) - {"target", "fold"}
    if names != expected:
        raise ValueError(f"Unmatched model families: {names ^ expected}")
    planned = {f"{m}__{v}" for models, variants in MODELS_AND_VARIANTS.items() for m in models for v in variants}
    if set(result) != planned:
        raise ValueError(f"Unmatched validation variants: {set(result) ^ planned}")
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Non-finite validation prediction")
    return result


def evaluate(directory, *, inputs=None):
    base = load_predictions(ORIGINAL, "validation")
    cell_folds = base.fold.groupby(level="cell")
    if not (cell_folds.nunique() == 1).all() or cell_folds.first().value_counts().to_dict() != {0: 14, 1: 14, 2: 14}:
        raise ValueError("Expected three disjoint outer validation folds of fourteen batteries")
    plan = json.loads((ORIGINAL / "weights.json").read_bytes())
    if validation_digest(base) != plan["validation_sha256"]:
        raise ValueError("Archived validation data differ from the frozen ensemble")
    recipes = plan["groups"]
    weights = recipes[GROUPS[0]]["shared"]
    if len(weights) != 5 or not np.isclose(sum(weights.values()), 1.) or any(v["shared"] != weights for v in recipes.values()):
        raise ValueError("Expected one shared ensemble across all six groups")
    shared = predict(base, weights)
    archive = pd.read_csv(ORIGINAL / "blend_validation.csv.gz").set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(archive.index, base.index)
    np.testing.assert_allclose(archive.shared, shared, rtol=0, atol=1e-12)
    actual = load_variants(directory if inputs is None else inputs, base)
    y = base.target.to_numpy()
    rows = {g: np.flatnonzero(base.index.get_level_values("group") == g) for g in GROUPS}
    metrics = []
    options = {name: {"baseline": base[name].to_numpy()} for name in set(base) - {"target", "fold"}}
    for column in actual:
        name, variant = column.split("__")
        if variant == "baseline":
            raise ValueError("The archived baseline is reserved")
        options[name][variant] = actual[column].to_numpy()
    for name in sorted(options):
        for variant, prediction in options[name].items():
            shift = prediction - options[name]["baseline"]
            for group, i in rows.items():
                record = dict(model=name, variant=variant, group=group, shared_weight=weights.get(name, 0.))

                def add(prefix, p):
                    r, m = pooled_scores(y[i], p)
                    record.update({f"{prefix}_rmse_pp": r, f"{prefix}_mape_pct": m})

                add("single", prediction[i])
                if name in weights:
                    add("shared", shared[i] + weights[name] * shift[i])
                w = recipes[group]["mixed"].get(name, 0.)
                record["group_weight"] = w
                if w:
                    add("group_blend", archive.mixed.to_numpy()[i] + w * shift[i])
                metrics.append(record)
    by_group = pd.DataFrame(metrics)
    by_group.to_csv(directory / "by_group.csv", index=False)
    cols = [f"{kind}_{metric}" for kind in ("single", "shared") for metric in METRICS]
    means = by_group.groupby(["model", "variant"], sort=True)[cols].mean()
    means["shared_weight"] = means.index.get_level_values("model").map(lambda n: weights.get(n, 0.))
    single_columns = ["single_" + metric for metric in METRICS]
    original_rows = by_group[by_group.variant == "baseline"][["model", "group", *single_columns]]
    paired = by_group.merge(original_rows, on=["model", "group"], suffixes=("", "_orig"), validate="many_to_one")
    paired["better_both"] = (
        (paired.single_rmse_pp < paired.single_rmse_pp_orig)
        & (paired.single_mape_pct < paired.single_mape_pct_orig)
    )
    means["groups_better_both"] = paired.groupby(["model", "variant"]).better_both.sum()
    for col in cols:
        original = means.xs("baseline", level="variant")[col].reindex(means.index.get_level_values("model"))
        means["gain_pct_" + col] = 100 * (1 - means[col] / original.to_numpy())
    means.to_csv(directory / "comparison.csv")

    def errors(p):
        return np.array([pooled_scores(y[i], p[i]) for i in rows.values()])

    # Select variants on the same validation folds. All five weights stay fixed.
    original_by_group = errors(shared)
    reference = original_by_group.mean(axis=0)
    members = list(weights)
    best_cost, best_pred, best = 1., shared, {n: "baseline" for n in members}
    combinations = 0
    for versions in itertools.product(*(options[n] for n in members)):
        combinations += 1
        p = sum(weights[n] * options[n][v] for n, v in zip(members, versions, strict=True))
        cost = max(errors(p).mean(axis=0) / reference)
        if cost < best_cost - 1e-12:
            best_cost, best_pred, best = cost, p, dict(zip(members, versions, strict=True))
    selected = errors(best_pred)
    group_table = pd.DataFrame(index=pd.Index(GROUPS, name="group"))
    for j, metric in enumerate(METRICS):
        group_table["baseline_" + metric] = original_by_group[:, j]
        group_table["selected_" + metric] = selected[:, j]
        group_table["gain_pct_" + metric] = 100 * (1 - selected[:, j] / original_by_group[:, j])
    cell_results = []
    for (group, cell), cell_idx in base.groupby(level=["group", "cell"]).indices.items():
        old = pooled_scores(y[cell_idx], shared[cell_idx])
        new = pooled_scores(y[cell_idx], best_pred[cell_idx])
        cell_results.append(dict(group=group, cell=cell, cycles=len(cell_idx),
                                 baseline_rmse_pp=old[0], baseline_mape_pct=old[1],
                                 selected_rmse_pp=new[0], selected_mape_pct=new[1],
                                 better_both=new[0] < old[0] and new[1] < old[1]))
    cells = pd.DataFrame(cell_results)
    cells.to_csv(directory / "selected_by_cell.csv", index=False)
    group_table["cells_better_both"] = cells.groupby("group").better_both.sum()
    group_table["cells_total"] = cells.groupby("group").size()
    group_table.to_csv(directory / "selected_by_group.csv")
    recipe = dict(variants=best, weights=weights, combinations=combinations,
                  criterion="min max(group_mean_metric / baseline_group_mean_metric)",
                  baseline=dict(zip(METRICS, reference, strict=True)),
                  selected=dict(zip(METRICS, selected.mean(axis=0), strict=True)),
                  seed=42, folds=3, cycles=len(base), cells=base.index.get_level_values("cell").nunique(),
                  n_models=len(options), n_alternatives=actual.shape[1], external_test_scored=False)
    (directory / "selection.json").write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf-8")
    print(f"{len(options)} base models, {actual.shape[1]} changes, {combinations} fixed-weight combinations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    evaluate(parser.parse_args().results)
