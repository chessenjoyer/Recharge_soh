"""Cross-fitted author PIKAN-medium blends for causal and offline SoH estimation."""

import argparse
import hashlib
import importlib.util
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts, search
from soh.liu.pikan_causal_blend_search import profiles, scoreable
from soh.cycle_data import cell_files, offline_minmax
from soh.liu.pikan_table71_blends import training_rows
from soh.liu.pikan_table71_challengers import estimator
from soh.liu.pikan_table71_filters import apply_filter
from soh.liu.pikan_wide_blends import verify_wide_locks
from recharge_baseline.pikan_catboost import author_module
from soh.xjtu.xjtu_b1_cellwise_upgrade import poly_ridge
from soh.xjtu.xjtu_matched_upgrade import TrendKernel
from soh.xjtu.xjtu_rw_filter_blend_audit import predict_filters, result_folder
from soh.constants import (
    AUTHOR_HONEST_BLENDS_AUTHOR_GRID as AUTHOR_GRID,
    AUTHOR_HONEST_BLENDS_EXTRAS as EXTRAS,
    AUTHOR_HONEST_BLENDS_HIST_GRID as HIST_GRID,
    AUTHOR_HONEST_BLENDS_MAX_PAIRS as MAX_PAIRS,
    AUTHOR_HONEST_BLENDS_OUT as OUT,
    AUTHOR_HONEST_BLENDS_PIKAN as PIKAN,
    AUTHOR_HONEST_BLENDS_RECOVERY_GRID as RECOVERY_GRID,
    AUTHOR_HONEST_BLENDS_TRACKS as TRACKS,
    AUTHOR_HONEST_BLENDS_TUNED as TUNED,
    CAUSAL_BLEND_SEARCH_POLICIES as POLICIES,
    LIU_COHORTS as COHORTS,
    LIU_REPO as REPO,
    TABLE71_BLENDS_NAMES as NAMES,
    WIDE_BLENDS_ADDED as ADDED,
    WIDE_BLENDS_MODELS as MODELS,
    WIDE_BLENDS_OUT as WIDE,
)


def author_class(device="cuda", *, repo=REPO, author_source=None):
    author_module(author_source)  # Load and verify the pinned KAN implementation.
    path = repo / "Model/PIKAN_medium.py"
    spec = importlib.util.spec_from_file_location("author_pikan_medium", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.device = str(device)
    return module.PIKAN_medium


def causal_scale(train, test):
    frame = pd.DataFrame(train)
    center = frame.median().fillna(0).to_numpy(dtype=np.float32)
    low, high = frame.quantile([.02, .98]).to_numpy(dtype=np.float32)
    scale = np.where(np.isfinite(high - low) & (high - low > 1e-10), (high - low) / 2, 1.)
    result = []
    for x in (train, test):
        out = np.clip((np.where(np.isfinite(x), x, center) - center) / scale, -1, 1).astype(np.float32)
        # The published dynamics branch differentiates the last coordinate, which is time.
        out[:, -1] = np.clip((x[:, -1] - low[-1]) / scale[-1] - 1, -1, 1)
        result.append(out)
    return result


def adjacent_pairs(frame, usable):
    cell = frame.cell.to_numpy()
    cycle = frame.cycle.to_numpy()
    okay = (cell[:-1] == cell[1:]) & (np.diff(cycle) == 1) & usable[:-1] & usable[1:]
    left = np.flatnonzero(okay)
    keep = training_rows(np.arange(len(left)), MAX_PAIRS)
    return left[keep], left[keep] + 1


def fused_epoch(model, rows, batch_size, rng, batches=None):
    """The published losses with both endpoints evaluated in a single forward pass."""
    model.train()
    before, after, y1, y2 = rows.tensors
    if batches is None:
        batches = torch.randperm(len(rows), device=before.device, generator=rng).split(batch_size)
    for ids in batches:
        ids = ids.to(before.device)
        u, residual = model.forward(torch.cat([before[ids], after[ids]]))
        left, right = u.chunk(2)
        fit = ((left - y1[ids]).square().mean() + (right - y2[ids]).square().mean()) / 2
        consistency = residual.square().mean()
        direction = torch.relu((right - left) * (y1[ids] - y2[ids])).sum()
        loss = fit + model.alpha * consistency + model.beta * direction
        model.optimizer1.zero_grad(set_to_none=True)
        model.optimizer2.zero_grad(set_to_none=True)
        loss.backward()
        model.optimizer1.step()
        model.optimizer2.step()


def predict_author(model_class, dev, x, z, track, variant=PIKAN, fused=False, fast_original=False, *, device="cuda"):
    usable = scoreable(dev)
    left, right = adjacent_pairs(dev, usable)
    if track == "causal":
        x_train, z = causal_scale(x[usable], z)
        matrix = np.empty(x.shape, dtype=np.float32)
        matrix[usable] = x_train
    else:
        matrix = x
    device = torch.device(device)
    torch.manual_seed(42)
    alpha, beta, epochs = AUTHOR_GRID[variant]
    args = SimpleNamespace(save_folder=None, log_dir=None, alpha=alpha, beta=beta, warmup_epochs=8,
                           warmup_lr=.0015, epochs=epochs, lr=.009, final_lr=.00025, lr_F=.001)
    model = model_class(args)
    y = dev.target.to_numpy(dtype=np.float32)[:, None]
    rows = TensorDataset(*(torch.as_tensor(value, device=device) for value in (matrix[left], matrix[right], y[left], y[right])))
    batch_size = 512 if len(left) < 2000 else 768
    loader = DataLoader(torch.arange(len(rows)) if fast_original else rows, batch_size=batch_size, shuffle=True)
    rng = torch.Generator(device=device).manual_seed(420)
    held = torch.as_tensor(z, dtype=torch.float32, device=device)
    estimates = []
    try:
        for epoch in range(1, epochs + 1):
            if fused:
                fused_epoch(model, rows, batch_size, rng)
            elif fast_original:
                fused_epoch(model, rows, batch_size, rng, batches=loader)
            else:
                model.train_one_epoch(epoch, loader)
            model.scheduler.step()
            if epoch in (epochs - 20, epochs - 10, epochs):
                model.eval()
                with torch.inference_mode():
                    estimates.append(torch.cat([model.predict(part).ravel() for part in held.split(8192)]).cpu().numpy())
    finally:
        model.clear_logger()
    result = np.mean(estimates, axis=0).astype(float)
    assert np.isfinite(result).all()
    return result


def predict_extra(name, x, y, held, extra_charge, test_charge):
    if name.startswith("Offline_HistGB"):
        ids = training_rows(np.arange(len(y)), 40_000)
        model = estimator("HistGB").set_params(**HIST_GRID.get(name, {"max_iter": 250}))
        x, held = np.column_stack([x, extra_charge]), np.column_stack([held, test_charge])
    elif name == "Offline_PolyRidge":
        ids = training_rows(np.arange(len(y)), 35_000)
        model = poly_ridge(20)
    else:
        ids = training_rows(np.arange(len(y)), 1300)
        x, held = np.column_stack([x, extra_charge]), np.column_stack([held, test_charge])
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), TrendKernel(.08, .5))
    return model.fit(x[ids], y[ids]).predict(held).astype(float)


def offline_charge(v):
    return v[:, [4, 5, 12, 13, 16, 22, 23, 30, 31]]


def wide_training(label, dev):
    prior = json.loads((WIDE / label / "wide_recipe_lock.json").read_text(encoding="utf-8"))
    values = pd.read_csv(result_folder(label) / "validation_predictions.csv")
    other = pd.read_csv(WIDE / label / "added_oof_predictions.csv")
    cols = ["cell", "cycle", "fold"]
    pd.testing.assert_frame_equal(values[cols], other[cols], check_exact=True)
    pd.testing.assert_frame_equal(values[cols[:2]], dev[cols[:2]], check_exact=True)
    np.testing.assert_array_equal(values.target.to_numpy(dtype=np.float32), dev.target.to_numpy())
    fold = values.drop_duplicates("cell").set_index("cell").fold.to_dict()
    assert dev.cell.map(fold).equals(values.fold)
    assert sorted(dev.cell.unique()) == prior["validation_cells"]
    wide = values.assign(**{name: other[name] for name in ADDED})
    forecasts = {name: apply_filter(dev, wide[name].to_numpy(), prior["filters"][name]) for name in MODELS}
    weights = prior["subsets"][0]["weights_pct"]
    forecasts["Wide5"] = sum(w / 100 * forecasts[model] for model, w in weights.items())
    return fold, forecasts


def train_predictions(label, dev, views, fold, model_class, track):
    values = views["CatBoost_raw"]
    inputs = values[:, :17]
    if track == "offline":
        inputs = offline_minmax(dev, inputs)
    names = (PIKAN, *EXTRAS) if track == "offline" else (PIKAN,)
    oof = {name: np.full(len(dev), np.nan) for name in names}
    for i in (1, 2, 3):
        held = dev.cell.map(fold).eq(i).to_numpy()
        train = ~held
        assert set(dev.cell.loc[train]).isdisjoint(dev.cell.loc[held])
        frame = dev.loc[train].reset_index(drop=True)
        oof[PIKAN][held] = predict_author(model_class, frame, inputs[train], inputs[held], track, fast_original=True)
        if track == "offline":
            active = train & scoreable(dev)
            for name in EXTRAS:
                oof[name][held] = predict_extra(name, inputs[active], dev.target.to_numpy()[active], inputs[held],
                                                offline_charge(values[active]), offline_charge(values[held]))
        print(f"{label} {track}: OOF fold {i} using original PIKAN-medium", flush=True)
    assert all(np.isfinite(p).all() for p in oof.values())
    return oof


def select(label, model_class, track):
    dataset, batch, group, nominal = COHORTS[NAMES.index(label)]
    paths, held_paths = cell_files(dataset, batch, group)
    assert set(paths).isdisjoint(held_paths)
    dev, views = profiles(paths, nominal, with_targets=True)
    fold, pool = wide_training(label, dev)
    oof = train_predictions(label, dev, views, fold, model_class, track)
    folder = OUT / track / label
    folder.mkdir(parents=True, exist_ok=True)
    dev.assign(fold=dev.cell.map(fold), **oof).to_csv(folder / "author_oof_predictions.csv", index=False)
    save_recipes(label, track, dev, fold, pool, oof)


def smooth(frame, pred, policy):
    if not policy.startswith("center"):
        return apply_filter(frame, pred, policy)
    width = int(policy.removeprefix("center"))
    result = pred.copy()
    for indices in frame.groupby("cell", sort=False).indices.values():
        if len(indices) >= width:
            result[indices] = savgol_filter(pred[indices], width, polyorder=2, mode="interp")
    return result


def save_recipes(label, track, dev, fold, base, oof, fused_variants=()):
    fit = scoreable(dev)
    labeled = dev.loc[fit].reset_index(drop=True)
    pool = {name: p[fit] for name, p in base.items()}
    filters = POLICIES if track == "causal" else (*POLICIES, "center7", "center15", "center25")
    filtered = {(name, policy): smooth(dev, forecast, policy)[fit] for name, forecast in oof.items() for policy in filters}
    bank = Validation(labeled, fold, {**pool, **filtered})
    scores, grid_rmse, grid_mape, grid_worst = bank.costs(np.eye(len(pool) + len(filtered)), 1)
    policies = {}
    for name in oof:
        assigned = [(scores[index], policy) for index, (model, policy) in enumerate(filtered, start=len(pool)) if model == name]
        policies[name] = min(assigned)[1]
    pool.update({name: filtered[name, policy] for name, policy in policies.items()})
    names = tuple(pool)
    validation = Validation(labeled, fold, pool)
    author_names = tuple(name for name in names if name in AUTHOR_GRID)
    options = search(validation, names, min_models=2, max_models=3, required_model=author_names)
    options.sort(key=lambda row: (row["validation_cost"], row["validation_rmse"], row["model_set"]))
    assert all(any(row["weights_pct"].get(name, 0) >= 1 for name in author_names) for row in options)
    score, rmse, mape, worst = validation.costs(np.eye(len(pool)), 1)
    for name in sorted(author_names, key=lambda name: score[names.index(name)]):
        i = names.index(name)
        options.append(dict(model_set=name, model_count=1, weights_pct={name: 100}, validation_cost=float(score[i]),
                            validation_rmse=float(rmse[i]), validation_mape=float(mape[i]), worst_fold_ratio=float(worst[i]),
                            continuous_converged=None))
    folder = OUT / track / label
    folder.mkdir(parents=True, exist_ok=True)
    tuning = [dict(label=label, track=track, candidate=name, policy=policy, chosen_policy=policy == policies[name],
                   validation_rmse=grid_rmse[i], validation_mape=grid_mape[i], validation_cost=scores[i],
                   worst_fold_ratio=grid_worst[i]) for i, (name, policy) in enumerate(filtered, start=len(base))]
    pd.DataFrame(tuning).to_csv(folder / "validation_tuning_grid.csv", index=False)
    locked = dict(label=label, track=track, validation_cells=sorted(dev.cell.unique()), candidate_names=names,
                  filters=policies, test_labels_read=False, weight_step=.01,
                  fused_variants=fused_variants, subsets=options)
    (folder / "author_recipes_locked.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")
    print(f"{label} {track} locked: {options[0]}", flush=True)


def tune(label, model_class, track):
    dataset, batch, group, nominal = COHORTS[NAMES.index(label)]
    paths, test_paths = cell_files(dataset, batch, group)
    assert set(paths).isdisjoint(test_paths)
    dev, views = profiles(paths, nominal, with_targets=True)
    fold, pool = wide_training(label, dev)
    folder = OUT / track / label
    prior = pd.read_csv(folder / "author_oof_predictions.csv")
    pd.testing.assert_frame_equal(dev[["cell", "cycle"]], prior[["cell", "cycle"]], check_exact=True)
    assert dev.cell.map(fold).equals(prior.fold)
    variants = [name for name in AUTHOR_GRID if name != PIKAN]
    if track == "offline":
        variants.extend(HIST_GRID)
    if label == "XJTU_B5":
        variants.extend(RECOVERY_GRID)
    extra = {name: np.full(len(dev), np.nan) for name in variants}
    raw = views["CatBoost_raw"]
    x = raw[:, :17] if track == "causal" else offline_minmax(dev, raw[:, :17])
    for n in (1, 2, 3):
        held = prior.fold.eq(n).to_numpy()
        frame = dev.loc[~held].reset_index(drop=True)
        assert set(frame.cell).isdisjoint(dev.cell[held])
        for name in AUTHOR_GRID.keys() - {PIKAN}:
            extra[name][held] = predict_author(model_class, frame, x[~held], x[held], track, name, fused=True)
        if track == "offline":
            fit = ~held & scoreable(dev)
            for name in HIST_GRID:
                extra[name][held] = predict_extra(name, x[fit], dev.target.to_numpy()[fit], x[held],
                                                 offline_charge(raw[fit]), offline_charge(raw[held]))
        if label == "XJTU_B5":
            recovered = predict_filters(frame, raw[~held], dev.loc[held, ["cell", "cycle"]].reset_index(drop=True), raw[held],
                                        None, torch.device("cuda"), configurations=RECOVERY_GRID)
            for name in RECOVERY_GRID:
                extra[name][held] = recovered[name]
        print(f"{label} {track} hyperparameters: OOF fold {n}", flush=True)
    assert all(np.isfinite(p).all() for p in extra.values())
    oof = {name: prior[name].to_numpy() for name in ((PIKAN, *EXTRAS) if track == "offline" else (PIKAN,))}
    oof.update(extra)
    before_tuning = folder / "initial_author_recipes_locked.json"
    if not before_tuning.exists():
        before_tuning.write_bytes((folder / "author_recipes_locked.json").read_bytes())
    save_recipes(label, track, dev, fold, pool, oof, fused_variants=sorted(AUTHOR_GRID.keys() - {PIKAN}))
    dev.assign(fold=dev.cell.map(fold), **extra).to_csv(folder / "hyperparameter_oof_predictions.csv", index=False)


def test(label, model_class, track):
    dataset, batch, group, nominal = COHORTS[NAMES.index(label)]
    paths, held_paths = cell_files(dataset, batch, group)
    folder = OUT / track / label
    payload = (folder / "author_recipes_locked.json").read_bytes()
    locked = json.loads(payload)
    dev, views = profiles(paths, nominal, with_targets=True)
    held, held_views = profiles(held_paths, nominal, with_targets=False)
    assert sorted(dev.cell.unique()) == locked["validation_cells"] and set(dev.cell).isdisjoint(held.cell)
    prior = json.loads((WIDE / label / "wide_recipe_lock.json").read_text(encoding="utf-8"))
    pd.testing.assert_frame_equal(held, pd.read_csv(WIDE / label / "test_rows_without_labels.csv"), check_exact=True)
    with np.load(WIDE / label / "base_predictions_without_labels.npz", allow_pickle=False) as saved:
        assert tuple(saved["candidate_names"]) == MODELS
        base = dict(zip(MODELS, saved["base"].T, strict=True))
    base["Wide5"] = sum(w / 100 * base[name] for name, w in prior["subsets"][0]["weights_pct"].items())
    x, z = views["CatBoost_raw"], held_views["CatBoost_raw"]
    a, b = x[:, :17], z[:, :17]
    if track == "offline":
        a, b = offline_minmax(dev, a), offline_minmax(held, b)
    predictions = {name: predict_author(model_class, dev, a, b, track, name,
                                       fused=name in locked.get("fused_variants", []), fast_original=True)
                   for name in AUTHOR_GRID if name in locked["filters"]}
    if track == "offline":
        keep = scoreable(dev)
        for name in (*EXTRAS, *HIST_GRID):
            if name not in locked["filters"]:
                continue
            predictions[name] = predict_extra(name, a[keep], dev.target.to_numpy()[keep], b,
                                              offline_charge(x[keep]), offline_charge(z))
    if any(name in locked["filters"] for name in RECOVERY_GRID):
        physical = predict_filters(dev, x, held, z, None, torch.device("cuda"), configurations=RECOVERY_GRID)
        predictions.update({name: physical[name] for name in RECOVERY_GRID})
    base.update({name: smooth(held, p, locked["filters"][name]) for name, p in predictions.items()})
    base = {name: base[name] for name in locked["candidate_names"]}
    evaluate_forecasts(label, locked["candidate_names"], payload, held, base, held_paths, folder)


def lock_path(track, label):
    return OUT / track / label / "author_recipes_locked.json"


def seal():
    assert all((OUT / track / label / "hyperparameter_oof_predictions.csv").is_file()
               for track, labels in TUNED.items() for label in labels)
    digests = {track: {label: hashlib.sha256(lock_path(track, label).read_bytes()).hexdigest() for label in NAMES} for track in TRACKS}
    for track, cases in digests.items():
        for label, digest in cases.items():
            checkpoint = OUT / track / label / "test_recipe_digest.txt"
            if checkpoint.is_file() and checkpoint.read_text(encoding="utf-8") != digest:
                raise ValueError(f"Recipe changed after evaluation started: {track} / {label}")
    (OUT / "all_author_locks.json").write_text(json.dumps(digests, indent=2), encoding="utf-8")


def verify_locks():
    manifest = json.loads((OUT / "all_author_locks.json").read_text(encoding="utf-8"))
    for track in TRACKS:
        for label in NAMES:
            assert hashlib.sha256(lock_path(track, label).read_bytes()).hexdigest() == manifest[track][label]
    return manifest


def tuned_model_scores(folder, locked):
    dev = pd.read_csv(folder / "author_oof_predictions.csv")
    dev["target"] = dev.target.astype(np.float32)
    hyper = folder / "hyperparameter_oof_predictions.csv"
    if hyper.is_file():
        additional = pd.read_csv(hyper)
        pd.testing.assert_frame_equal(dev[["cell", "cycle", "fold"]], additional[["cell", "cycle", "fold"]], check_exact=True)
        dev = dev.assign(**{name: additional[name] for name in locked["filters"] if name in additional})
    cells, base = wide_training(locked["label"], dev)
    keep = scoreable(dev)
    pool = {name: p[keep] for name, p in base.items()}
    for name, policy in locked["filters"].items():
        pool[name] = smooth(dev, dev[name].to_numpy(), policy)[keep]
    val = Validation(dev.loc[keep].reset_index(drop=True), cells, pool)
    score, r, m, worst = val.costs(np.eye(len(pool)), 1)
    return [dict(label=locked["label"], track=locked["track"], candidate=name, policy=locked["filters"][name],
                 validation_rmse=r[i], validation_mape=m[i], validation_cost=score[i], worst_fold_ratio=worst[i])
            for i, name in enumerate(pool) if name in locked["filters"]]


def report():
    manifest = verify_locks()
    controls, whole, tuning, configs = [], [], [], []
    prior_summary = pd.read_csv(WIDE / "wide_winners_by_group.csv").set_index("label")
    for track in TRACKS:
        for label in NAMES:
            result = pd.read_csv(OUT / track / label / "all_subset_metrics.csv").assign(track=track)
            assert result.locked_sha256.eq(manifest[track][label]).all()
            locked = json.loads(lock_path(track, label).read_text(encoding="utf-8"))
            names = locked["candidate_names"]
            configs.extend(tuned_model_scores(OUT / track / label, locked))
            count = len(names)
            plain = sum(name not in AUTHOR_GRID for name in names)
            expected = count - plain + count * (count - 1) // 2 - plain * (plain - 1) // 2
            expected += (count * (count-1) * (count-2) - plain * (plain-1) * (plain-2)) // 6
            assert len(result) == expected
            weights = result.weights_pct.map(json.loads)
            assert weights.map(lambda w: set(w).intersection(AUTHOR_GRID) and min(w.values()) >= 1 and sum(w.values()) == 100).all()
            grid = OUT / track / label / "validation_tuning_grid.csv"
            if grid.is_file():
                tuning.append(pd.read_csv(grid))
            whole.append(result.assign(rank_oof=np.arange(1, len(result) + 1)))
            probe = weights.map(lambda w: any(name in w for name in ("PhysicalFilter", *RECOVERY_GRID)))
            anchored = weights.map(lambda w: "Wide5" in w)
            for kind, mask in (("blend", result.model_count.gt(1)), ("with_recovery_filter", probe), ("wide_with_pikan", anchored),
                               ("wide_with_pikan_and_recovery", anchored & probe),
                               ("author_pikan_only", result.model_count.eq(1))):
                controls.append(result.loc[mask].iloc[0].to_dict() | {"recipe_type": kind})
    pd.concat(whole, ignore_index=True).to_csv(OUT / "all_pikan_blends.csv", index=False)
    table = pd.DataFrame(controls)
    expanded = []
    for row in table.itertuples():
        weights = json.loads(row.weights_pct)
        anchor = weights.pop("Wide5", 0)
        for name, weight in json.loads(prior_summary.loc[row.label, "weights_pct"]).items():
            if anchor:
                weights[name] = round(weights.get(name, 0) + anchor * weight / 100, 2)
        expanded.append(weights)
    table["expanded_model_count"] = [len(weights) for weights in expanded]
    table["expanded_weights_pct"] = [json.dumps(weights, separators=(",", ":")) for weights in expanded]
    table.to_csv(OUT / "selected_pikan_blends.csv", index=False)
    (OUT / "hyperparameter_settings.json").write_text(json.dumps(dict(
        pikan={name: dict(alpha=values[0], beta=values[1], epochs=values[2]) for name, values in AUTHOR_GRID.items()},
        extra_histgb=HIST_GRID,
        extra_recovery={name: dict(recovery_limit=cfg.recovery_limit, balance=cfg.balance) for name, cfg in RECOVERY_GRID.items()},
        tuned_cohorts=TUNED,
    ), indent=2), encoding="utf-8")
    if tuning:
        pd.concat(tuning, ignore_index=True).to_csv(OUT / "hyperparameter_validation_results.csv", index=False)
    pd.DataFrame(configs).to_csv(OUT / "configuration_oof_summary.csv", index=False)
    for track in TRACKS:
        part = table.query("track == @track and recipe_type == 'blend'")
        print(track, flush=True)
        print(part[["label", "weights_pct", "author_rmse", "author_mape", "both_below_table", "both_below_workbook"]]
              .round(5).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "tune", "seal", "test", "report"), required=True)
    parser.add_argument("--groups", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--tracks", nargs="+", choices=TRACKS, default=TRACKS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--ready-only", action="store_true", help="Test independent cohorts whose validation choices are already locked.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    verify_wide_locks()
    if args.stage in ("seal", "report"):
        (seal if args.stage == "seal" else report)()
    else:
        if args.stage == "test" and not args.ready_only:
            verify_locks()
        author = author_class()
        with threadpool_limits(limits=2):
            for label in args.groups:
                for track in args.tracks:
                    folder = OUT / track / label
                    marker = {"select": "author_recipes_locked.json", "tune": "hyperparameter_oof_predictions.csv",
                              "test": "all_subset_metrics.csv"}[args.stage]
                    if args.resume and (folder / marker).is_file():
                        continue
                    if args.stage == "test":
                        if not lock_path(track, label).is_file() or (label in TUNED[track] and not (folder / "hyperparameter_oof_predictions.csv").is_file()):
                            if args.ready_only:
                                print(f"{label} {track}: validation still running", flush=True)
                                continue
                            raise FileNotFoundError(f"Validation recipe incomplete: {track} / {label}")
                        digest = hashlib.sha256(lock_path(track, label).read_bytes()).hexdigest()
                        frozen = folder / "test_recipe_digest.txt"
                        if frozen.is_file() and frozen.read_text(encoding="utf-8") != digest:
                            raise ValueError(f"Recipe changed since test began: {track} / {label}")
                        frozen.write_text(digest, encoding="utf-8")
                    {"select": select, "tune": tune, "test": test}[args.stage](label, author, track)


if __name__ == "__main__":
    main()
