"""Cross-fit the physical CatBoost filter and audit members of the Table 7.1 blends."""

import argparse
from dataclasses import asdict
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from soh.liu.pikan_causal_blend_search import choose_weights, learner, profiles, scoreable
from soh.liu.pikan_mit_confirm import held_out_order
from soh.liu.pikan_table71 import author_metric_audit, cell_files
from soh.liu.pikan_table71_blends import paper_thresholds
from soh.liu.pikan_table71_filters import apply_filter
from recharge_baseline.pikan_catboost import author_module
from soh.xjtu.xjtu_rw_neural_filter import predict, train
from soh.xjtu.xjtu_rw_physics_hybrid import evaluate
from soh.constants import (
    CAUSAL_BLEND_SEARCH_MODELS as MODELS,
    CAUSAL_BLEND_SEARCH_OUT as CAUSAL,
    DEFAULT_SEED as SEED,
    LIU_COHORTS as COHORTS,
    LIU_OUT as TABLE,
    TABLE71_BLENDS_NAMES as NAMES,
    XJTU_RW_FILTER_BLEND_AUDIT_FILTERS as FILTERS,
    XJTU_RW_FILTER_BLEND_AUDIT_LARGE_TRAIN as LARGE_TRAIN,
    XJTU_RW_FILTER_BLEND_AUDIT_OUT as OUT,
    XJTU_RW_FILTER_BLEND_AUDIT_RW as RW,
    XJTU_RW_NEURAL_FILTER_EPOCHS as EPOCHS,
    XJTU_RW_NEURAL_FILTER_HISTORY as HISTORY,
)


def result_folder(label):
    return RW if label == "XJTU_B5" else OUT / label


def predict_filters(dev, x, held, z, kan, device, *, held_anchor=None, train_options=None, configurations=None,
                    anchor_learner=learner):
    assert set(dev.cell).isdisjoint(held.cell)
    valid = scoreable(dev)
    anchor = np.full(len(dev), np.nan)
    folds = GroupKFold(n_splits=min(3, dev.cell.nunique())).split(dev, groups=dev.cell)
    for fit, val in folds:
        assert set(dev.cell.iloc[fit]).isdisjoint(dev.cell.iloc[val])
        anchor[val] = anchor_learner("CatBoost_raw", dev, x, fit[valid[fit]], x[val], kan, device)
    assert np.isfinite(anchor).all()
    anchor_held = (anchor_learner("CatBoost_raw", dev, x, np.flatnonzero(valid), z, kan, device)
                   if held_anchor is None else held_anchor)
    result = {"CatBoost_raw": anchor_held}
    train_rows = dev.loc[valid].reset_index(drop=True)
    for name, cfg in (FILTERS if configurations is None else configurations).items():
        model, norm = train(cfg, train_rows, x[valid], anchor[valid], SEED, device, **(train_options or {}))
        p, rate, _, recovery = predict(model, norm, held, z, anchor_held, device)
        assert np.isfinite(p).all()
        assert np.max(np.abs(recovery)) <= cfg.recovery_limit + 1e-8
        if cfg.nonnegative:
            assert np.min(rate) >= 0
        for indices in held.groupby("cell", sort=False).indices.values():
            prefix = indices[:max(1, len(indices) // 2)]
            q, *_ = predict(model, norm, held.iloc[prefix].reset_index(drop=True), z[prefix], anchor_held[prefix], device)
            np.testing.assert_allclose(p[prefix], q, atol=3e-7, rtol=0)
        result[name] = p
    return result


def freeze(case, label, kan, device):
    dataset, batch, group, nominal = case
    train_paths, test_paths = cell_files(dataset, batch, group)
    baseline, out = CAUSAL / label, result_folder(label)
    assert set(train_paths).isdisjoint(test_paths)
    dev, views = profiles(train_paths, nominal, with_targets=True)
    stored = pd.read_csv(baseline / "validation_predictions.csv")
    pd.testing.assert_frame_equal(stored[["cell", "cycle"]], dev[["cell", "cycle"]], check_exact=True)
    np.testing.assert_array_equal(stored.target.to_numpy(dtype=np.float32), dev.target.to_numpy())
    fold_map = stored.drop_duplicates("cell").set_index("cell").fold.to_dict()
    assert dev.cell.map(fold_map).equals(stored.fold)
    source = json.loads((baseline / "frozen_recipe.json").read_text(encoding="utf-8"))
    assert source["validation_folds"] == fold_map
    oof = {name: stored[name].to_numpy() for name in MODELS}
    oof.update({name: np.full(len(dev), np.nan) for name in FILTERS})
    x = views["CatBoost_raw"]
    train_options = LARGE_TRAIN if len(dev) > 12_000 else {}
    for fold in sorted(set(fold_map.values())):
        val = stored.fold.eq(fold).to_numpy()
        a, b = (dev.loc[mask].reset_index(drop=True) for mask in (~val, val))
        forecasts = predict_filters(a, x[~val], b.drop(columns="target"), x[val], kan, device,
                                    held_anchor=oof["CatBoost_raw"][val], train_options=train_options)
        for name in FILTERS:
            oof[name][val] = forecasts[name]
        print(f"{label} validation fold {fold}: new filter forecasts generated on held-out cells", flush=True)
    assert all(np.isfinite(values).all() for values in oof.values())

    result, pairs, singles, triples = choose_weights(dev, oof, fold_map, refine=True, member_audit=True)
    scalar = singles.drop_duplicates("model").set_index("model")
    standalone = {name: {"members": {name: dict(weight=1., filter=row["policy"])},
                         "validation": {key: float(row[key]) for key in ("rmse", "mape", "cost")}}
                  for name, row in scalar.iterrows()}
    recipes = {"Open_blend": {key: result[key] for key in ("members", "validation")},
               "Previous_locked_blend": {key: source[key] for key in ("members", "validation")}}
    recipes.update({f"Single_{name}": record for name, record in standalone.items()})
    recipes.update({f"With_{name}": record for name, record in result["with_member"].items()})
    recipes.update({f"Without_{name}": record for name, record in result["without_member"].items()})
    out.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(out / "validation_pair_grid.csv", index=False)
    singles.to_csv(out / "validation_single_models.csv", index=False)
    pd.DataFrame(triples).to_csv(out / "validation_triple_search.csv", index=False)
    dev.assign(fold=stored.fold, **oof).to_csv(out / "validation_predictions.csv", index=False)
    frozen = dict(training_cells=sorted(dev.cell.unique()), folds=fold_map, test_labels_read=False,
                  weight_step=.01, seed=SEED, history=HISTORY, epochs=EPOCHS,
                  filter_training=train_options,
                  filters={name: asdict(cfg) for name, cfg in FILTERS.items()}, recipes=recipes)
    (out / "frozen_recipes.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    for name in ("Open_blend", "With_PhysicalFilter", "Without_PhysicalFilter", "Previous_locked_blend"):
        print(label, name, recipes[name], flush=True)


def test(case, label, kan, device):
    dataset, batch, group, nominal = case
    train_paths, test_paths = cell_files(dataset, batch, group)
    out = result_folder(label)
    frozen_bytes = (out / "frozen_recipes.json").read_bytes()
    frozen = json.loads(frozen_bytes)
    dev, x = profiles(train_paths, nominal, with_targets=True)
    test_frame, z = profiles(test_paths, nominal, with_targets=False)
    assert sorted(dev.cell.unique()) == frozen["training_cells"]
    assert set(dev.cell).isdisjoint(test_frame.cell)
    assert frozen["filters"] == {name: asdict(cfg) for name, cfg in FILTERS.items()}
    fitted = predict_filters(dev, x["CatBoost_raw"], test_frame, z["CatBoost_raw"], kan, device,
                             train_options=frozen.get("filter_training", {}))
    good = np.flatnonzero(scoreable(dev))
    for name in MODELS:
        if name not in fitted:
            fitted[name] = learner(name, dev, x[name], good, z[name], kan, device)

    weights = frozen["recipes"]
    forecasts = {}
    for key, spec in weights.items():
        members = spec["members"]
        np.testing.assert_allclose(sum(item["weight"] for item in members.values()), 1, atol=1e-10, rtol=0)
        forecasts[key] = sum(info["weight"] * apply_filter(test_frame, fitted[name], info["filter"])
                             for name, info in members.items())
        assert np.isfinite(forecasts[key]).all()
    test_frame.assign(**forecasts).to_csv(out / "test_predictions_without_labels.csv", index=False)

    # The held-out target is loaded after the model choices and predictions are written.
    raw_target = np.concatenate([pd.read_csv(p, usecols=["capacity"]).capacity.to_numpy() for p in test_paths])
    test_frame["target"] = (raw_target / nominal).astype(np.float32)
    reference, paper, workbook = [pd.read_csv(TABLE / f"{name}.csv")
                                  for name in ("test_predictions", "published_table71", "published_workbook_check")]
    matched = reference.loc[reference.dataset.eq(dataset) & reference.group.eq(group)].reset_index(drop=True)
    indices = held_out_order(test_frame, matched)
    valid = scoreable(test_frame)
    bounds = paper_thresholds(dataset, group, paper, workbook)
    rows = []
    for scope, frame, mask in (("full", test_frame.loc[valid].reset_index(drop=True), valid), ("article_rows", matched, indices)):
        for name, forecast in forecasts.items():
            p = forecast[mask]
            assert np.isfinite(p).all()
            audit = author_metric_audit(dataset, frame.target.to_numpy(dtype=np.float32), p) if scope == "article_rows" else {}
            rows.append(dict(method=name, scope=scope, rows=len(frame), cells=frame.cell.nunique(),
                             oof_score_scope="original_candidate_pool" if name == "Previous_locked_blend" else "expanded_candidate_pool",
                             **{f"oof_{key}": value for key, value in weights[name]["validation"].items()},
                             blend=" + ".join(f"{spec['weight']:.0%} {key} ({spec['filter']})" for key, spec in weights[name]["members"].items()),
                             recipe_sha256=hashlib.sha256(frozen_bytes).hexdigest(), **bounds, **evaluate(frame, p), **audit))
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "metrics.csv", index=False)
    by_method = scores.query("scope == 'article_rows'").set_index("method")
    by_member = []
    for name in (*MODELS, *FILTERS):
        row = {"model": name}
        for key, recipe_name in (("single", f"Single_{name}"), ("with", f"With_{name}"), ("without", f"Without_{name}")):
            metrics = by_method.loc[recipe_name]
            row.update({f"{key}_{field}": metrics[field] for field in ("oof_cost", "author_rmse", "author_mape", "rising_pairs_pct", "blend")})
        by_member.append(row)
    pd.DataFrame(by_member).to_csv(out / "comparison_by_member.csv", index=False)
    columns = ["method", "oof_rmse", "oof_mape", "oof_cost", "author_rmse", "author_mape", "rising_pairs_pct"]
    print(f"{label}\n{by_method[columns[1:]].round(5).to_string()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze", "test"), required=True)
    parser.add_argument("--groups", nargs="+", choices=NAMES, default=["XJTU_B5"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=3):
        stage = freeze if args.stage == "freeze" else test
        kan = author_module().KAN
        marker = "frozen_recipes.json" if args.stage == "freeze" else "comparison_by_member.csv"
        for label in args.groups:
            if args.resume and (result_folder(label) / marker).exists():
                continue
            stage(COHORTS[NAMES.index(label)], label, kan, torch.device("cuda"))


if __name__ == "__main__":
    main()
