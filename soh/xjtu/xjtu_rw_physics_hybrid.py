"""Evaluate a degradation-constrained neural estimator and a CatBoost hybrid."""
import argparse
from dataclasses import asdict, replace
import json

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F

from soh.liu.pikan_mit_confirm import held_out_order, load
from soh.liu.pikan_table71 import aggregate, author_metric_audit, cell_files
from soh.liu.pikan_table71_challengers import estimator, make_reader
from soh.liu.pikan_xjtu_confirm import references
from soh.xjtu.xjtu_pikan_matched_upgrade import score
from soh.constants import (
    LIU_OUT as TABLE,
    XJTU_RW_PHYSICS_HYBRID_ANCHOR as ANCHOR,
    XJTU_RW_PHYSICS_HYBRID_BURN_IN as BURN_IN,
    XJTU_RW_PHYSICS_HYBRID_EPOCHS as EPOCHS,
    XJTU_RW_PHYSICS_HYBRID_GRID as GRID,
    XJTU_RW_PHYSICS_HYBRID_LABEL_SCALE as LABEL_SCALE,
    XJTU_RW_PHYSICS_HYBRID_LAGS as LAGS,
    XJTU_RW_PHYSICS_HYBRID_OUT as OUT,
    XJTU_RW_PHYSICS_HYBRID_RATE_GRID as RATE_GRID,
    XJTU_RW_PHYSICS_HYBRID_SEEDS as SEEDS,
    XJTU_RW_PHYSICS_HYBRID_TOLERANCE as TOLERANCE,
)


def fit_tree(x, y, seed):
    return estimator("CatBoost").set_params(random_seed=seed).fit(x, y)


def crossfit_tree(x, frame, folds, seed):
    output = np.empty(len(frame))
    for tr, va in folds:
        model = fit_tree(x[tr], frame.target.to_numpy()[tr], seed)
        output[va] = model.predict(x[va])
    return output


def physics_pairs(meta):
    earlier, later = [], []
    age = meta.cycle.to_numpy()
    for idx in meta.groupby("cell", sort=False).indices.values():
        for lag in LAGS:
            a, b = idx[:-lag], idx[lag:]
            keep = age[a] >= BURN_IN
            earlier.extend(a[keep])
            later.extend(b[keep])
    return np.asarray(earlier, dtype=int), np.asarray(later, dtype=int)


class SoHNet(nn.Module):
    def __init__(self, n, residual, limit):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1),
        )
        self.residual, self.limit = residual, limit
        if residual:
            nn.init.zeros_(self.body[-1].weight)
            nn.init.zeros_(self.body[-1].bias)

    def forward(self, inputs, base):
        raw = self.body(inputs).ravel()
        if self.residual:
            return base + torch.tanh(raw) * self.limit
        return base + raw * LABEL_SCALE


class RateSoHNet(SoHNet):
    """A second head estimates capacity loss per cycle, constrained to be nonnegative."""

    def __init__(self, n, residual, limit):
        super().__init__(n, residual, limit)
        self.rate_head = nn.Sequential(nn.Linear(n, 24), nn.SiLU(), nn.Linear(24, 1))

    def rate(self, values):
        return .001 * F.softplus(self.rate_head(values).ravel())


def fit_network(config, x, frame, base, seed, device, *, epochs=EPOCHS, batch_size=256, epoch_rows=None):
    torch.manual_seed(seed)
    if config.residual:
        x = np.column_stack([x, base])
    else:
        base = np.full(len(frame), frame.target.mean())
    center = pd.DataFrame(x).median().fillna(0).to_numpy()
    x = np.where(np.isfinite(x), x, center)
    bounds = np.quantile(x, [.1, .9], axis=0)
    scale = np.maximum((bounds[1] - bounds[0]) / 2, np.maximum(np.std(x, axis=0) * .1, 1e-8))
    values = torch.as_tensor(np.arcsinh((x - center) / scale), dtype=torch.float32, device=device)
    anchor = torch.as_tensor(base, dtype=torch.float32, device=device)
    y = torch.as_tensor(frame.target.to_numpy(), dtype=torch.float32, device=device)
    older, newer = (torch.as_tensor(a, device=device) for a in physics_pairs(frame))
    assert len(older) > 0
    cycles = torch.as_tensor(frame.cycle.to_numpy(), dtype=torch.float32, device=device)
    model_type = RateSoHNet if config.law == "rate" else SoHNet
    model = model_type(x.shape[1], config.residual, config.correction_limit).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.018)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0003)
    batches = torch.Generator(device=device).manual_seed(seed + 1000)
    pairs = torch.Generator(device=device).manual_seed(seed + 2000)
    for _ in range(epochs):
        sampled = torch.randperm(len(y), device=device, generator=batches)[:epoch_rows]
        for batch in sampled.split(batch_size):
            opt.zero_grad(set_to_none=True)
            p = model(values[batch], anchor[batch])
            loss = F.smooth_l1_loss((p - y[batch]) / LABEL_SCALE, torch.zeros_like(p), beta=.18)
            if config.physical_weight:
                take = torch.randint(len(older), (256,), device=device, generator=pairs)
                a, b = older[take], newer[take]
                both = torch.cat([a, b])
                first, second = model(values[both], anchor[both]).chunk(2)
                delta = second - first
                if config.law == "rate":
                    k0, k1 = model.rate(values[both]).chunk(2)
                    loss_balance = (delta + (cycles[b] - cycles[a]) * (k0 + k1) / 2) / LABEL_SCALE
                    physical = F.smooth_l1_loss(loss_balance, torch.zeros_like(loss_balance), beta=.12)
                else:
                    growth = F.relu((delta - TOLERANCE) / LABEL_SCALE)
                    physical = growth.square().mean()
                loss += config.physical_weight * physical
            loss.backward()
            opt.step()
        schedule.step()
    info = dict(center=center, scale=scale, anchor_mean=float(np.mean(base)))
    return model.eval(), info


@torch.inference_mode()
def predict_network(model, stats, x, base, device):
    if model.residual:
        x = np.column_stack([x, base])
    else:
        base = np.full(len(x), stats["anchor_mean"])
    loc, scale = stats["center"], stats["scale"]
    values = np.arcsinh((np.where(np.isfinite(x), x, loc) - loc) / scale)
    t = torch.as_tensor(values, dtype=torch.float32, device=device)
    b = torch.as_tensor(base, dtype=torch.float32, device=device)
    return model(t, b).cpu().numpy().astype(float)


def stability(frame, prediction):
    a, b = physics_pairs(frame)
    growth = np.maximum(prediction[b] - prediction[a] - TOLERANCE, 0)
    per_cell = np.array([score(frame.target.to_numpy()[i], prediction[i])["rmse"]
                         for i in frame.groupby("cell", sort=False).indices.values()])
    return dict(worst_cell_rmse=float(per_cell.max()), rising_pairs_pct=100 * float(np.mean(growth > 0)),
                growth_excess_pp=100 * float(growth.mean()))


def evaluate(frame, forecasts):
    values = aggregate(frame, forecasts)
    return {**values, **stability(frame, forecasts)}


def best_group(table, residual, physical):
    pool = table.loc[table.residual.eq(residual) & table.physical_weight.gt(0).eq(physical)].copy()
    ratio = pool[["macro_rmse", "macro_mape"]] / pool[["macro_rmse", "macro_mape"]].min()
    return int(pool.assign(worst=ratio.max(axis=1), average=ratio.mean(axis=1))
               .sort_values(["worst", "average", "candidate"]).iloc[0].candidate)


def choose_ensemble(frame, predictions, allowed):
    trials = []
    for key in allowed:
        for weight in (.2, .4, .6, .8, 1.0):
            estimate = weight * predictions[key] + (1 - weight) * predictions[ANCHOR]
            trials.append(dict(candidate=key, neural_weight=weight, **evaluate(frame, estimate)))
    table = pd.DataFrame(trials)
    vals = table[["macro_rmse", "macro_mape"]]
    ratio = vals / vals.min()
    return table.assign(worst=ratio.max(axis=1), average=ratio.mean(axis=1)).sort_values(
        ["worst", "average", "growth_excess_pp"]
    )


def tune(dev, x, device):
    n = len(dev)
    folds = list(GroupKFold(n_splits=3).split(dev, groups=dev.cell))
    oof = {ANCHOR: np.empty(n), **{i: np.empty(n) for i in range(len(GRID))}}
    for block, (tr, va) in enumerate(folds, start=1):
        inner = dev.iloc[tr].reset_index(drop=True)
        inner_cv = list(GroupKFold(n_splits=2).split(inner, groups=inner.cell))
        tr_base = crossfit_tree(x[tr], inner, inner_cv, 42)
        base = fit_tree(x[tr], inner.target.to_numpy(), 42).predict(x[va])
        oof[ANCHOR][va] = base
        for i, config in enumerate(GRID):
            model, scaler = fit_network(config, x[tr], inner, tr_base, 42, device)
            oof[i][va] = predict_network(model, scaler, x[va], base, device)
        print(f"Outer fold {block}/{len(folds)} finished", flush=True)
    trial = pd.DataFrame([dict(candidate=i, **asdict(config), **evaluate(dev, oof[i]))
                          for i, config in enumerate(GRID)])
    picks = {
        "neural": best_group(trial, False, False),
        "physical_neural": best_group(trial, False, True),
        "residual": best_group(trial, True, False),
        "physical_residual": best_group(trial, True, True),
    }
    ensemble = choose_ensemble(dev, oof, [picks["physical_neural"], picks["physical_residual"]])
    return trial, picks, ensemble, folds, oof


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment")
    device = torch.device("cuda")
    reader = make_reader()
    train_paths, test_paths = cell_files("XJTU", 4, "RW")
    train, train_views, _ = load(train_paths, reader, 2.0)
    test, test_views, matched = load(test_paths, reader, 2.0)
    idx = held_out_order(test, matched)
    x, z = train_views["baseline"].to_numpy(), test_views["baseline"].to_numpy()
    assert set(train.cell).isdisjoint(test.cell)
    assert (len(train), len(test), len(matched)) == (1191, 344, 322)
    compatible = pd.read_csv(TABLE / "test_predictions.csv")
    compatible = compatible.loc[compatible.dataset.eq("XJTU") & compatible.group.eq("RW")].reset_index(drop=True)
    assert matched[["cell", "cycle", "next_cycle"]].equals(compatible[["cell", "cycle", "next_cycle"]])
    np.testing.assert_array_equal(matched.target, compatible.target.to_numpy(dtype=np.float32))

    validated, picks, ensemble, folds, oof = tune(train, x, device)
    validated.to_csv(OUT / "validation.csv", index=False)
    ensemble.to_csv(OUT / "blend_validation.csv", index=False)
    dev_preds = {key: oof[candidate] for key, candidate in picks.items()}
    train.assign(catboost=oof[ANCHOR], **dev_preds).to_csv(OUT / "validation_predictions.csv", index=False)
    blend = ensemble.iloc[0]
    neural_weight = float(blend.neural_weight)
    mix_candidate = int(blend.candidate)
    # Repeat the direct and residual controls with the same correction budget as their physics counterparts.
    paired = {key: replace(GRID[picks[key]], physical_weight=0)
              for key in ("physical_neural", "physical_residual")}
    specifications = dict(
        train_cells=train.cell.unique().tolist(), test_cells=test.cell.unique().tolist(), seeds=list(SEEDS),
        rows=dict(train=len(x), test=len(z), matched=len(matched)), picks={k: asdict(GRID[i]) for k, i in picks.items()},
        paired_controls={k: asdict(value) for k, value in paired.items()},
        blend_from=asdict(GRID[mix_candidate]), neural_weight=neural_weight,
        lags=list(LAGS), min_cycle=BURN_IN, rise_tolerance=TOLERANCE, epochs=EPOCHS,
        validation="Three nested group folds; whole cells held out; blend selected jointly on macro RMSE and MAPE",
    )
    (OUT / "protocol.json").write_text(json.dumps(specifications, indent=2), encoding="utf-8")
    print("Selected:", specifications["picks"], "blend weight:", neural_weight, flush=True)
    limits = references("RW", pd.read_csv(TABLE / "published_table71.csv"),
                        pd.read_csv(TABLE / "published_workbook_check.csv"))
    rows = []
    prediction_store = {}
    for seed in SEEDS:
        tree = fit_tree(x, train.target.to_numpy(), seed)
        base = tree.predict(z)
        x_oof = crossfit_tree(x, train, folds, seed)
        selected_models = {
            **{key: GRID[i] for key, i in picks.items()},
            "same_neural_without_physics": paired["physical_neural"],
            "same_residual_without_physics": paired["physical_residual"],
        }
        trained = {}
        estimates = {ANCHOR: base}
        for key, config in selected_models.items():
            if config not in trained:
                model, scaler = fit_network(config, x, train, x_oof, seed, device)
                trained[config] = predict_network(model, scaler, z, base, device)
                if config.physical_weight:
                    asset = dict(state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                                 normalization={k: torch.as_tensor(v) for k, v in scaler.items()}, config=asdict(config))
                    torch.save(asset, OUT / f"{key}_{seed}.pt")
            estimates[key] = trained[config]
        selected = trained[GRID[mix_candidate]]
        estimates["physical_ensemble"] = (1 - neural_weight) * base + neural_weight * selected
        for method, p in estimates.items():
            prediction_store[f"{method}_{seed}"] = p
            for scope, frame, values in (("full", test, p), ("matched", matched, p[idx])):
                detail = author_metric_audit("XJTU", frame.target.to_numpy(), values) if scope == "matched" else {}
                rows.append(dict(method=method, seed=seed, scope=scope, **evaluate(frame, values), **detail))
        pd.DataFrame(rows).to_csv(OUT / "metrics_per_seed.csv", index=False)
        print(f"Seed {seed}: " + ", ".join(
            f"{k} {score(matched.target, p[idx])['rmse']:.4f}" for k, p in estimates.items()
            if k in (ANCHOR, "physical_neural", "physical_residual", "physical_ensemble")
        ), flush=True)
    test.assign(in_article_scope=test.index.isin(idx), **prediction_store).to_csv(OUT / "predictions.csv", index=False)
    marks = pd.DataFrame(rows)
    outcomes = marks.groupby(["scope", "method"]).agg(
        runs=("seed", "nunique"), rmse=("macro_rmse", "mean"), mape=("macro_mape", "mean"),
        rmse_sd=("macro_rmse", "std"), mape_sd=("macro_mape", "std"), worst_cell_rmse=("worst_cell_rmse", "mean"),
        rising_pairs_pct=("rising_pairs_pct", "mean"), growth_excess_pp=("growth_excess_pp", "mean"),
        article_rmse=("author_rmse", "mean"), article_mape=("author_mape", "mean"),
    )
    outcomes.to_csv(OUT / "summary.csv")
    (OUT / "article_reference.json").write_text(json.dumps(limits, indent=2), encoding="utf-8")
    print(outcomes.round(5).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate-law", action="store_true", help="Fit a nonnegative degradation-rate balance.")
    if parser.parse_args().rate_law:
        OUT = OUT.parent / "rw_physics_rate_hybrid"
        GRID = RATE_GRID
    run()


if __name__ == "__main__":
    main()
