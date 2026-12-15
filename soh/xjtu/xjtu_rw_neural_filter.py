"""Causal neural fusion of CatBoost and a nonnegative capacity-loss rate."""
import argparse
from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.nn import functional as F

from soh.liu.pikan_mit_confirm import held_out_order, load
from soh.liu.pikan_table71 import author_metric_audit, cell_files
from soh.liu.pikan_table71_challengers import make_reader
from soh.liu.pikan_table71_filters import apply_filter
from soh.xjtu.xjtu_rw_physics_hybrid import crossfit_tree, evaluate, fit_tree, physics_pairs
from soh.constants import (
    XJTU_RW_NEURAL_FILTER_CONFIGS as CONFIGS,
    XJTU_RW_NEURAL_FILTER_EPOCHS as EPOCHS,
    XJTU_RW_NEURAL_FILTER_HISTORY as HISTORY,
    XJTU_RW_NEURAL_FILTER_OUT as OUT,
    XJTU_RW_NEURAL_FILTER_RECOVERY_CONFIGS as RECOVERY_CONFIGS,
    XJTU_RW_NEURAL_FILTER_SCALE as SCALE,
    XJTU_RW_NEURAL_FILTER_SMOOTHERS as SMOOTHERS,
    XJTU_RW_PHYSICS_HYBRID_SEEDS as SEEDS,
)


def make_inputs(meta, x, base):
    cycle = meta.cycle.to_numpy(dtype=float)
    index = np.arange(len(meta))
    earlier = pd.Series(index).groupby(meta.cell, sort=False)
    refs = np.column_stack([earlier.shift(j).fillna(pd.Series(index)).to_numpy(dtype=int) for j in HISTORY])
    time_delta = cycle[:, None] - cycle[refs]
    past = base[refs]
    diff = base[:, None] - past
    # The last four columns describe current CC/CV charge and duration in their original units.
    signals = np.column_stack([np.log1p(cycle), base, diff, diff / np.maximum(1, time_delta), x[:, [4, 5, 12, 13]]])
    return {name: np.asarray(value, dtype=np.float32) for name, value in
            dict(signals=signals, base=base, past=past, time_delta=time_delta).items()}


class CausalFilter(nn.Module):
    def __init__(self, n, config, hidden=(20, 12)):
        super().__init__()
        self.config = config
        first, second = hidden
        self.mlp = nn.Sequential(nn.Linear(n, first), nn.SiLU(), nn.Linear(first, second), nn.SiLU(), nn.Linear(second, 2))
        if config.recovery_limit:
            self.recovery = nn.Sequential(nn.Linear(n, second), nn.SiLU(), nn.Linear(second, 1))

    def forward(self, batch):
        level, drift = self.mlp(batch["signals"]).T
        rate = .0015 * (F.softplus(drift) if self.config.nonnegative else drift)
        gate = torch.sigmoid(level) * .75
        backcast = batch["past"] - batch["time_delta"] * rate[:, None]
        prior = backcast.median(dim=1).values
        mixed = batch["base"] + gate * (prior - batch["base"])
        reversible = (self.config.recovery_limit * torch.tanh(self.recovery(batch["signals"]).ravel())
                      if self.config.recovery_limit else torch.zeros_like(mixed))
        return mixed + reversible, rate, gate, mixed, reversible


def tensors(data, scale, device):
    center, spread = scale
    centered = np.arcsinh(np.nan_to_num((data["signals"] - center) / spread, nan=0, posinf=10, neginf=-10))
    merged = {**data, "signals": centered}
    return {k: torch.as_tensor(v, device=device) for k, v in merged.items()}


def normalization(signals):
    values = pd.DataFrame(signals)
    center = values.median().fillna(0).to_numpy(dtype=np.float32)
    field = (values.quantile(.9) - values.quantile(.1)).fillna(0).to_numpy(dtype=np.float32) / 2
    return center, np.maximum(field, 1e-6)


def filter_loss(model, config, data, y, cycle, batch, a, b):
    h, _, _, _, reversible = model({k: v[batch] for k, v in data.items()})
    loss = F.smooth_l1_loss((h - y[batch]) / SCALE, torch.zeros_like(h), beta=.45)
    if config.recovery_limit:
        loss += .12 * (reversible / config.recovery_limit).square().mean()
    if config.balance:
        ids = torch.cat([a, b])
        _, rate, _, score, _ = model({k: v[ids] for k, v in data.items()})
        h1, h2 = score.chunk(2)
        r1, r2 = rate.chunk(2)
        residual = (h2 - h1 + (cycle[b] - cycle[a]) * (r1 + r2) / 2) / SCALE
        loss += config.balance * F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.3)
    return loss


def train(config, dev, x, base, seed, device, *, batch_size=256, max_batches=None, epochs=EPOCHS):
    torch.manual_seed(seed)
    gathered = make_inputs(dev, x, base)
    scale = normalization(gathered["signals"])
    data = tensors(gathered, scale, device)
    model = CausalFilter(len(scale[0]), config).to(device)
    y = torch.as_tensor(dev.target.to_numpy(), dtype=torch.float32, device=device)
    cycle = torch.as_tensor(dev.cycle.to_numpy(), device=device)
    earlier, later = (torch.as_tensor(a, device=device) for a in physics_pairs(dev))
    opt = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0005)
    row_generator = torch.Generator(device=device).manual_seed(seed + 600)
    pair_generator = torch.Generator(device=device).manual_seed(seed + 800)
    for _ in range(epochs):
        order = torch.randperm(len(y), generator=row_generator, device=device)
        if max_batches is not None:
            order = order[:max_batches * batch_size]
        for batch in order.split(batch_size):
            opt.zero_grad(set_to_none=True)
            a = b = None
            if config.balance:
                p = torch.randint(len(earlier), (192,), device=device, generator=pair_generator)
                a, b = earlier[p], later[p]
            loss = filter_loss(model, config, data, y, cycle, batch, a, b)
            loss.backward()
            opt.step()
        schedule.step()
    return model.eval(), scale


@torch.inference_mode()
def predict(model, scale, frame, x, base, device):
    p, r, a, _, reversible = model(tensors(make_inputs(frame, x, base), scale, device))
    return p.cpu().numpy().astype(float), r.cpu().numpy(), a.cpu().numpy(), reversible.cpu().numpy()


def rank(rows):
    results = pd.DataFrame(rows)
    measures = results[["macro_rmse", "macro_mape"]]
    frac = measures / measures.min()
    return results.assign(worst=frac.max(axis=1), mean=frac.mean(axis=1)).sort_values(["worst", "mean"])


def run(recovery=False):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    reader = make_reader()
    training, testing = cell_files("XJTU", 4, "RW")
    train_data, inputs, _ = load(training, reader, 2.)
    test, test_inputs, matched = load(testing, reader, 2.)
    idx = held_out_order(test, matched)
    x, z = inputs["baseline"].to_numpy(), test_inputs["baseline"].to_numpy()
    assert (len(train_data), len(test), len(matched)) == (1191, 344, 322)
    assert set(train_data.cell).isdisjoint(test.cell)
    folds = list(GroupKFold(n_splits=3).split(train_data, groups=train_data.cell))
    oof = {i: np.empty(len(train_data)) for i in range(len(CONFIGS))}
    tree_oof = np.empty(len(train_data))
    for i, (tr, va) in enumerate(folds, start=1):
        a, b = [train_data.iloc[k].reset_index(drop=True) for k in (tr, va)]
        fit_oof = crossfit_tree(x[tr], a, list(GroupKFold(n_splits=2).split(a, groups=a.cell)), 42)
        anchor = fit_tree(x[tr], a.target.to_numpy(), 42).predict(x[va])
        tree_oof[va] = anchor
        for k, config in enumerate(CONFIGS):
            m, scale = train(config, a, x[tr], fit_oof, 42, device)
            oof[k][va] = predict(m, scale, b, x[va], anchor, device)[0]
        print(f"Neural filter fold {i}/3", flush=True)
    validation = rank([dict(candidate=i, **asdict(cfg), **evaluate(train_data, oof[i]))
                       for i, cfg in enumerate(CONFIGS)])
    filtered = rank([dict(policy=p, **evaluate(train_data, apply_filter(train_data, tree_oof, p))) for p in SMOOTHERS])
    validation.to_csv(OUT / "validation.csv", index=False)
    filtered.to_csv(OUT / "smoother_validation.csv", index=False)
    best = validation.loc[validation.balance.gt(0) & validation.recovery_limit.gt(0).eq(recovery)].iloc[0]
    choices = {
        "unconstrained_neural_filter": CONFIGS[0],
        "nonnegative_rate_only": CONFIGS[1],
        "physics_neural_filter": CONFIGS[int(best.candidate)],
    }
    policy = filtered.iloc[0].policy
    (OUT / "protocol.json").write_text(json.dumps(dict(
        models={k: asdict(v) for k, v in choices.items()}, history=list(HISTORY), conventional_smoother=policy,
        epochs=EPOCHS, train_cells=train_data.cell.unique().tolist(), test_cells=test.cell.unique().tolist(),
        note="The tree inputs for neural training are cross-fitted on disjoint cells.",
    ), indent=2), encoding="utf-8")

    rows, arrays = [], {}
    for seed in SEEDS:
        b_train = crossfit_tree(x, train_data, folds, seed)
        b_test = fit_tree(x, train_data.target.to_numpy(), seed).predict(z)
        forecasts = {"CatBoost": b_test, "CatBoost_validated_filter": apply_filter(test, b_test, policy)}
        for name, conf in choices.items():
            model, scale = train(conf, train_data, x, b_train, seed, device)
            p, rates, gates, reversible = predict(model, scale, test, z, b_test, device)
            forecasts[name] = p
            if name == "physics_neural_filter":
                arrays[f"rate_{seed}"], arrays[f"gate_{seed}"] = rates, gates
                if recovery:
                    arrays[f"reversible_{seed}"] = reversible
                torch.save(dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                                normalizer=[torch.as_tensor(a) for a in scale], config=asdict(conf)),
                           OUT / f"filter_{seed}.pt")
        for name, p in forecasts.items():
            arrays[f"{name}_{seed}"] = p
            for scope, frame, values in (("matched", matched, p[idx]), ("full", test, p)):
                article = author_metric_audit("XJTU", frame.target.to_numpy(), values) if scope == "matched" else {}
                rows.append(dict(seed=seed, method=name, scope=scope, **evaluate(frame, values), **article))
        pd.DataFrame(rows).to_csv(OUT / "metrics_per_seed.csv", index=False)
        print(f"Filter seed {seed}: {evaluate(matched, forecasts['physics_neural_filter'][idx])['macro_rmse']:.4f}", flush=True)
    test.assign(in_article_scope=test.index.isin(idx), **arrays).to_csv(OUT / "predictions.csv", index=False)
    counts = pd.DataFrame(rows)
    summary = counts.groupby(["scope", "method"]).agg(
        runs=("seed", "count"), rmse=("macro_rmse", "mean"), mape=("macro_mape", "mean"),
        rmse_sd=("macro_rmse", "std"), mape_sd=("macro_mape", "std"),
        article_rmse=("author_rmse", "mean"), article_mape=("author_mape", "mean"),
        rising_pairs_pct=("rising_pairs_pct", "mean"), growth_excess_pp=("growth_excess_pp", "mean"),
        worst_cell_rmse=("worst_cell_rmse", "mean"),
    )
    summary.to_csv(OUT / "summary.csv")
    print(summary.round(5).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery", action="store_true", help="Include a separately bounded reversible correction.")
    args = parser.parse_args()
    if args.recovery:
        OUT = OUT.parent / "rw_physics_recovery_filter"
        CONFIGS = RECOVERY_CONFIGS
    run(recovery=args.recovery)


if __name__ == "__main__":
    main()
