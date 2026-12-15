"""Train PINN and Transformer variants on the exact XJTU PI-EKAN protocol."""

import argparse
from dataclasses import asdict
import importlib.util
import json
import math
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from soh.yohannes.xjtu_piekan_matched_benchmark import checked_archive, inputs, metric, other_archived_models
from soh.constants import (
    NCMNetworkConfig as Config,
    PROJECT_ROOT as ROOT,
    XJTU_PHYSICS_MATCHED_FEATURES as FEATURES,
    XJTU_PHYSICS_MATCHED_OUT as OUT,
    XJTU_PIEKAN_MATCHED_BENCHMARK_AUTHOR as AUTHOR,
    XJTU_PIEKAN_MATCHED_BENCHMARK_SEEDS as SEEDS,
)


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_point_models():
    wang = ROOT / "artifacts/article_sources/wang_pinn4soh_full"
    liu = ROOT / "artifacts/article_sources/pikan/Model/efficient_kan.py"
    for path in (AUTHOR / "main_pi_ekan.py", wang / "Model/Model.py", liu):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See experiments/soh/README.md for pinned source setup.")
    sys.path.insert(0, str(AUTHOR))
    try:
        from main_pi_ekan import Config as AuthorConfig
        from model.pi_ekan import PIEKAN
    finally:
        sys.path.remove(str(AUTHOR))

    sys.path.insert(0, str(wang))
    try:
        pinn4soh = load_source("wang_pinn", wang / "Model/Model.py")
    finally:
        sys.path.pop(0)
    kan = load_source("liu_kan", liu).KAN

    def build_pinn():
        predictor = nn.Sequential(pinn4soh.MLP(8, 32, 3, 60), pinn4soh.Predictor(32))
        for layer in predictor.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
        return predictor, pinn4soh.MLP(17, 1, 3, 50), None

    def build_pikan():
        return kan([8, 30, 30, 16, 16, 1]), kan([16, 30, 30, 1]), None

    def build_pi_ekan():
        args = AuthorConfig()
        args.F_input_dim = 17  # x (8), SoH (1), and all input gradients (8)
        base = PIEKAN(args)
        return base.solution_u, base.dynamical_F, base

    return {"MLP": build_pinn, "PINN4SOH": build_pinn, "PIKAN": build_pikan, "PI-EKAN": build_pi_ekan}


class CausalTransformer(nn.Module):
    def __init__(self, window, width=24, heads=4, input_dim=len(FEATURES)):
        super().__init__()
        self.heads = heads
        self.embed = nn.Linear(input_dim, width)
        self.position = nn.Parameter(torch.zeros(window, width))
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.attention_output = nn.Linear(width, width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                 nn.GELU(), nn.Linear(width * 2, width))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.register_buffer("causal", torch.ones(window, window, dtype=torch.bool).tril())
        self.register_buffer("diagonal", torch.eye(window, dtype=torch.bool))

    def forward(self, x, observed):
        x = self.embed(x) + self.position
        batch, length, width = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        # Empty leading queries can attend to themselves. Real queries ignore padding.
        mask = (self.causal & observed[:, None, :]) | self.diagonal
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, :, :])
        x = x + self.attention_output(attention.transpose(1, 2).reshape(batch, length, width))
        x = x + self.ffn(x)
        return 0.9 + 0.1 * self.output(x[:, -1])


def windows(x1, x2, cells, cycles, length, last_only):
    """Return aligned windows for both ends of each author pair."""
    left, right = [], []
    for cell in dict.fromkeys(cells):
        ids = np.flatnonzero(cells == cell)
        cell_cycles = cycles[ids]
        if not np.all(np.diff(cell_cycles) > 0):
            raise ValueError(f"Non-increasing cycles in {cell}")
        if not np.array_equal(x1[ids[1:]], x2[ids[:-1]]):
            raise ValueError(f"Pair chain broken for {cell}")
        local = np.concatenate([x1[ids], x2[ids[-1:]]])
        local = np.concatenate([np.zeros((length - 1, x1.shape[1]), dtype=x1.dtype), local])
        row = np.arange(len(ids) + 1)[:, None]
        observed = row + np.arange(length) >= length - 1
        history = local[row + np.arange(length)]
        left.append((history[:-1], observed[:-1]))
        right.append((history[1:], observed[1:]))
    a = tuple(torch.from_numpy(np.concatenate(columns)) for columns in zip(*left))
    if not torch.equal(a[0][:, -1], torch.from_numpy(x1)) or not torch.all(a[1][:, -1]):
        raise ValueError("Window endpoint differs from the author input")
    if last_only:
        return (a,)
    b = tuple(torch.from_numpy(np.concatenate(columns)) for columns in zip(*right))
    if not torch.equal(b[0][:, -1], torch.from_numpy(x2)):
        raise ValueError("Window right endpoint differs from the training pair")
    return a, b


def tensors(data, device, length):
    result = {}
    # Recover original index units from the author's train-only affine transform.
    processor = data["processor"]
    lower = float(processor.norm_min["cycle_index"])
    span = float(processor.norm_max["cycle_index"]) - lower
    for part in ("train", "valid", "test"):
        x1, x2, y1, y2 = data[part].dataset.tensors
        if length == 1:
            result[part] = ((x1.to(device),), (x2.to(device),), y1.to(device), y2.to(device), None)
            continue
        cells = np.asarray(data["sample_cells"][part])
        cycles = np.asarray(data["sample_cycle_indices"][part], dtype=np.int64)
        a, *rest = windows(x1.numpy(), x2.numpy(), cells, cycles, length, last_only=part != "train")
        a = tuple(item.to(device) for item in a)
        if part != "train":
            result[part] = a, None, y1.to(device), None, None
            continue
        b = tuple(item.to(device) for item in rest[0])
        next_cycles = np.rint((x2[:, -1].numpy() + 1.0) * span / 2 + lower).astype(np.int64)
        if not np.all(next_cycles > cycles):
            raise ValueError("Expected increasing cycle indices within each pair")
        delta_root = torch.from_numpy(np.sqrt(next_cycles + 1) - np.sqrt(cycles + 1))
        result[part] = a, b, y1.to(device), y2.to(device), delta_root.float().to(device)[:, None]
    return result


@torch.inference_mode()
def infer(model, x):
    model.eval()
    return torch.cat([model(*batch) for batch in zip(*(a.split(1024) for a in x))])


def train(config, seed, splits, builders, device):
    torch.manual_seed(seed)
    sequence = config.model == "Transformer"
    physics = config.physics
    a, b, y1, y2, delta_root = splits["train"]
    if sequence:
        predictor = CausalTransformer(config.window, input_dim=a[0].shape[-1])
        dynamics, adaptive = None, None
    else:
        predictor, dynamics, adaptive = builders[config.model]()
    predictor.to(device)
    modules = nn.ModuleList([predictor])
    if dynamics is not None and physics:
        modules.append(dynamics.to(device))
    if adaptive is not None:
        modules = nn.ModuleList([adaptive.to(device)])
    groups = [{"params": predictor.parameters(), "lr": config.lr}]
    if dynamics is not None and physics:
        groups.append({"params": dynamics.parameters(), "lr": 0.001})
    if adaptive is not None:
        groups.append({"params": [adaptive.log_sigma_squared_data, adaptive.log_sigma_squared_pde,
                                  adaptive.log_sigma_squared_mono], "lr": 0.0004})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-5, fused=device.type == "cuda")
    x_val, _, y_val, _, _ = splits["valid"]
    rate = None
    if sequence and physics:
        # Fit a common diffusion-limited loss rate on the training pairs only.
        rate = (torch.sum((y1 - y2) * delta_root) / delta_root.square().sum()).clamp_min(0)
    best = (math.inf, 0, None)
    trace = []
    batch_order = torch.Generator(device=device).manual_seed(seed)
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        modules.train()
        progress = max(epoch - 5, 0) / max(config.epochs - 5, 1)
        multiplier = min(epoch / 5, 1.0) * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
        optimizer.param_groups[0]["lr"] = config.lr * multiplier
        for ids in torch.randperm(len(y1), device=device, generator=batch_order).split(config.batch):
            features = tuple(torch.cat((x[ids], z[ids])) for x, z in zip(a, b))
            target = torch.cat((y1[ids], y2[ids]))
            residual = None
            if adaptive is not None:
                pred, residual = adaptive.compute_pde_residual(features[0])
            elif dynamics is not None and physics:
                x = features[0].requires_grad_()
                pred = predictor(x)
                gradients, = torch.autograd.grad(pred.sum(), x, create_graph=True)
                state = gradients if config.model == "PINN4SOH" else gradients[:, :-1]
                residual = gradients[:, -1:] - dynamics(torch.cat((x, pred, state), dim=1))
            else:
                pred = predictor(*features)
            data_loss = F.mse_loss(pred, target)
            if physics:
                u1, u2 = pred.chunk(2)
                direction = F.relu((u2 - u1) * (y1[ids] - y2[ids])).mean()
                if adaptive is not None:
                    loss = adaptive.compute_adaptive_loss(data_loss, residual.square().mean(), direction)[0]
                    loss = loss + 0.001 * (predictor.regularization_loss() + dynamics.regularization_loss())
                elif sequence:
                    residual = u2 - u1 + rate * delta_root[ids]
                    loss = data_loss + physics * (residual.square().mean() + direction)
                else:
                    loss = data_loss + physics * residual.square().mean() + direction
            else:
                loss = data_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(modules.parameters(), 1.0)
            optimizer.step()
        val_rmse = F.mse_loss(infer(predictor, x_val), y_val).sqrt().item() * 100
        if not math.isfinite(val_rmse):
            raise ValueError(f"Non-finite validation error for {config}, seed {seed}")
        trace.append(val_rmse)
        if val_rmse < best[0]:
            best = val_rmse, epoch, {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}
        if epoch - best[1] >= 26 and epoch >= 50:
            break
    predictor.load_state_dict(best[2])
    stats = dict(best_epoch=best[1], epochs_ran=epoch, validation_rmse=best[0],
                 seconds=round(time.perf_counter() - started, 2), validation_curve=trace,
                 rate=None if rate is None else rate.item(),
                 parameters=sum(p.numel() for p in predictor.parameters()))
    return predictor, best[2], stats


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def describe(predictions, meta, archive):
    assert len(predictions)
    table = pd.concat(predictions, ignore_index=True)
    all_models = pd.concat([table, *archive], ignore_index=True)
    per_seed = pd.DataFrame([dict(model=model, seed=seed, **metric(rows))
                             for (model, seed), rows in all_models.groupby(["model", "seed"])])
    by_cell = pd.DataFrame([dict(model=model, seed=seed, cell=cell, n=len(rows), **metric(rows))
                             for (model, seed, cell), rows in all_models.groupby(["model", "seed", "cell"])])
    by_regime = all_models.assign(regime=all_models.cell.str.split("_", n=1).str[0])
    by_regime = pd.DataFrame([dict(model=model, seed=seed, regime=regime, n=len(rows), **metric(rows))
                             for (model, seed, regime), rows in by_regime.groupby(["model", "seed", "regime"])])
    summary = per_seed.groupby("model").agg(
        runs=("seed", "size"), rmse=("rmse", "mean"), rmse_std=("rmse", "std"),
        mae=("mae", "mean"), mape=("mape", "mean"), cell_macro_rmse=("cell_macro_rmse", "mean"),
        worst_cell_rmse=("worst_cell_rmse", "mean")).sort_values("rmse")
    ensembles = [dict(model=model, runs=len(g) // len(meta), **metric(meta.assign(prediction=(
        g.pivot(index=["cell", "cycle"], columns="seed", values="prediction")
        .reindex(pd.MultiIndex.from_frame(meta[["cell", "cycle"]])).mean(axis=1).to_numpy()))))
        for model, g in all_models.groupby("model")]
    per_seed.to_csv(OUT / "metrics_per_seed.csv", index=False)
    by_cell.to_csv(OUT / "metrics_per_cell.csv", index=False)
    by_regime.to_csv(OUT / "metrics_per_regime.csv", index=False)
    summary.to_csv(OUT / "metrics.csv")
    pd.DataFrame(ensembles).sort_values("rmse").to_csv(OUT / "metrics_ensembles.csv", index=False)
    table.to_csv(OUT / "test_predictions.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--smoke", action="store_true", help="Run only three epochs per model")
    parser.add_argument("--resume", action="store_true", help="Continue from the last completed seed")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    global OUT
    if args.smoke:
        OUT = OUT.with_name(OUT.name + "_smoke")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoints").mkdir(exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(2)
    print(torch.cuda.get_device_name(device) if device.type == "cuda" else str(device), flush=True)
    data, _, _, _, meta = inputs()
    reference = checked_archive(data, meta["test"])
    assert [len(data[f"{part}_cells"]) for part in ("train", "val", "test")] == [19, 5, 6]
    assert len(meta["test"]) == 2536
    assert not meta["test"].duplicated(["cell", "cycle"]).any()
    archive = [*reference, *other_archived_models(meta["test"])]
    builders = make_point_models()
    prepared = {length: tensors(data, device, length) for length in (1, 5, 10, 20)}
    max_epochs = 3 if args.smoke else 135
    trials, records, predictions = [], [], []

    def fit(config, seed, final_name=None):
        run = prepared[config.window]
        predictor, state, stats = train(config, seed, run, builders, device)
        row = dict(**asdict(config), seed=seed, **stats)
        print(f"{final_name or 'validation'} {config.model} L={config.window} "
              f"lambda={config.physics:g} seed={seed}: val {stats['validation_rmse']:.4f} pp "
              f"at {stats['best_epoch']}/{stats['epochs_ran']} ({stats['seconds']:.1f} s)", flush=True)
        if final_name is not None:
            torch.save(state, OUT / "checkpoints" / f"{final_name}_{seed}.pth")
            prediction = infer(predictor, run["test"][0]).cpu().numpy().ravel()
            if not np.isfinite(prediction).all():
                raise ValueError(f"Non-finite predictions for {final_name}, seed {seed}")
            records.append(dict(row, name=final_name))
            predictions.append(meta["test"].assign(model=final_name, seed=seed, prediction=prediction))
        return row

    def select(configs):
        validation = [(fit(config, 31), config) for config in configs]
        trials.extend(row for row, _ in validation)
        save_json(OUT / "validation_search.json", trials)
        return min(validation, key=lambda item: item[0]["validation_rmse"])[1]

    seeds = list(SEEDS)[:args.runs]
    if args.resume:
        protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
        for part, key in (("train", "train"), ("validation", "val"), ("test", "test")):
            if protocol[f"{part}_cells"] != data[f"{key}_cells"]:
                raise ValueError(f"Resume requires the original {part} batteries")
        if (protocol["seeds"] != seeds or protocol["features"] != list(FEATURES)
                or protocol["train_pairs"] != len(data["train"].dataset)
                or protocol["validation_rows"] != len(meta["valid"])):
            raise ValueError("Resume requires the original seeds, training rows and feature schema")
        configs = {name: Config(**values) for name, values in protocol["configs"].items()}
        records = json.loads((OUT / "training.json").read_text(encoding="utf-8"))
        prior = pd.read_csv(OUT / "test_predictions.csv", dtype={"target": np.float32, "prediction": np.float32})
        predictions = [rows for _, rows in prior.groupby(["model", "seed"], sort=False)]
        manifest = meta["test"]
        for rows in predictions:
            pd.testing.assert_frame_equal(rows[manifest.columns].reset_index(drop=True), manifest)
        finished = {(row["name"], row["seed"]) for row in records}
        if finished != set(prior[["model", "seed"]].itertuples(index=False, name=None)):
            raise ValueError("Training log and prediction file disagree")
    else:
        mlp = Config("MLP", .003, epochs=max_epochs)
        pinn = select([Config("PINN4SOH", .003, physics=w, epochs=max_epochs) for w in (.01, .1)])
        pikan = select([Config("PIKAN", .003, physics=w, epochs=max_epochs, batch=768) for w in (.01, .1)])
        piekan = Config("PI-EKAN", .01, physics=1, epochs=max_epochs)
        plain = select([Config("Transformer", .002, window=n, epochs=max_epochs) for n in (5, 10, 20)])
        constrained = select([Config("Transformer", plain.lr, plain.window, w, max_epochs) for w in (1, 5, 20)])
        configs = {"MLP": mlp, "PINN4SOH adapted": pinn, "PIKAN compact": pikan,
                   "PI-EKAN retrained": piekan, "Transformer": plain, "PI-Transformer": constrained}
        save_json(OUT / "protocol.json", dict(
            train_cells=data["train_cells"], validation_cells=data["val_cells"], test_cells=data["test_cells"],
            train_pairs=len(data["train"].dataset), validation_rows=len(meta["valid"]), test_rows=len(meta["test"]),
            validation_search_seed=31, author_label_parity_runs=len(reference), features=FEATURES,
            objective="current discharge capacity / 2 Ah", seeds=seeds,
            configs={name: asdict(config) for name, config in configs.items()},
            torch_version=torch.__version__, device=str(device), smoke=args.smoke,
        ))
        meta["test"].to_csv(OUT / "test_manifest.csv", index=False)
        finished = set()
    summary = None
    for seed in seeds:
        if all((name, seed) in finished for name in configs):
            continue
        for name, config in configs.items():
            if (name, seed) not in finished:
                fit(config, seed, final_name=name)
        save_json(OUT / "training.json", records)
        summary = describe(predictions, meta["test"], archive)
        print(f"Saved metrics through seed {seed}", flush=True)
    if summary is None:
        summary = pd.read_csv(OUT / "metrics.csv").set_index("model")
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
