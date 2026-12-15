"""Compare sizes of physics-informed models on the pooled XJTU validation folds."""

import argparse
from contextlib import contextmanager, nullcontext
import importlib
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from filelock import FileLock

from experiments.xjtu_pooled.protocol import KEY, NOMINAL_AH, Protocol, flatten
from experiments.xjtu_pooled_physics import liu, paper_models
from soh.constants import AUTHOR_REFIT_COMMITS, XJTU_PENG2026_COMMIT
from soh.cycle_data import verify_commit
from soh.peng import liu_models
from soh.peng.data import WANG_DATA_COMMIT, targets, training_context


OUT = Path(__file__).parent / "results"
ARCHIVE = Path(liu.__file__).parent / "results"
SEED = 42
LIU = {"liu_" + n.lower(): n for n in (*liu.MODELS, "PIKAN_small")}
NAMES = (*LIU, *paper_models.MODELS)
VARIANTS = (*((n, "wide") for n in NAMES), *((n, "all_rows") for n in LIU),
            *((n, "rotating_pairs") for n in paper_models.MODELS))
MODULE = {
    **{k: "Model." + v for k, v in LIU.items()},
    "liu_pikan_paired": "Model.PIKAN_opt",
    "wang_pinn4soh": "Model.Model",
    "zhao_pgkan": "Model.PGKAN",
    "yohannes_pi_ekan": "model.pi_ekan",
}


@contextmanager
def wider_solution(name):
    """Widen the solution encoder while keeping the physics network, inputs and loss fixed."""
    module = importlib.import_module(MODULE[name])
    if name in ("liu_pinn_opt", "wang_pinn4soh"):
        original = module.MLP.__init__

        def wide_mlp(self, **kwargs):
            if kwargs["input_dim"] == 17:
                assert kwargs["hidden_dim"] == 60
                kwargs["hidden_dim"] = 90
            original(self, **kwargs)

        with patch.object(module.MLP, "__init__", wide_mlp):
            yield
    elif name == "yohannes_pi_ekan":
        original = module.PIEfficientKAN

        def wide_ekan(layers_hidden, **kwargs):
            widths = [17, 30, 1] if list(layers_hidden) == [17, 20, 1] else layers_hidden
            return original(layers_hidden=widths, **kwargs)

        with patch.object(module, "PIEfficientKAN", wide_ekan):
            yield
    else:
        original = module.KAN
        replacements = {
            (17, 60, 60, 32): [17, 90, 90, 32],
            (17, 60, 32): [17, 90, 32],
            (17, 34, 1): [17, 51, 1],
            (2, 4): [2, 6],
            (4, 1): [6, 1],
        }

        def wide_kan(layers_hidden, **kwargs):
            return original(replacements.get(tuple(layers_hidden), layers_hidden), **kwargs)

        with patch.object(module, "KAN", wide_kan):
            yield


def liu_fit(protocol, model, cls, fold, variant, device):
    source, held = map(flatten, protocol.split(fold))
    y = targets(source, NOMINAL_AH)
    _, context = training_context(protocol.api, y, SEED)
    stop, stop_y, stop_ids, split = liu_models.stopping_data(
        source, protocol.api, NOMINAL_AH, SEED, context, device)
    all_rows = variant == "all_rows"
    indices = np.arange(len(y)) if all_rows else None
    refit = liu_models.matrices(source, held, protocol.api, NOMINAL_AH, SEED, context, device, indices=indices)
    if all_rows:
        inner = [c for c in source if c.cell_id in split["fit_cells"]]
        validation = [c for c in source if c.cell_id in split["stop_cells"]]
        inner_n = sum(len(c.rows) for c in inner)
        larger = liu_models.matrices(inner, validation, protocol.api, NOMINAL_AH, SEED, None,
                                     device, indices=np.arange(inner_n))
        # Preserve the exact inner stopping observations used by the 2,048-row baseline.
        stop = (*larger[:3], stop[3])
    if model == "liu_pikan_small":
        cols = [list(protocol.api.data.FEATURE_COLS).index("CV charge time"), 16]
        def subset(data):
            x, y, neighbor, query = data
            return x[:, cols], y, neighbor, query[:, cols]
        stop, refit = subset(stop), subset(refit)

    name = LIU[model]
    with patch.object(liu_models, "PHYSICS", liu_models.PHYSICS | {name}):
        early = liu_models.fit_predict(name, cls, stop, SEED, device, liu.EPOCHS, liu.WARMUP,
                                       monitor=(stop_y, stop_ids, liu.PATIENCE))
        pred = liu_models.fit_predict(name, cls, refit, SEED, device, liu.EPOCHS, liu.WARMUP,
                                      limit=early["best_epoch"])
    frame = protocol.rows(held).set_index(KEY).assign(pred=np.asarray(pred, dtype=np.float64))
    n = len(refit[1])
    return frame, dict(best_epoch=early["best_epoch"], stopped_epoch=early["stopped_epoch"],
                       fit_rows=len(stop[1]), stop_rows=len(stop_y), refit_rows=n,
                       refit_adjacent_pairs=int((refit[2] != torch.arange(n, device=device)).sum()))


def run_one(artifacts, pgkan, out, model, variant, *, parameters_only=False):
    if (variant == "all_rows" and model not in LIU) or (variant == "rotating_pairs" and model in LIU):
        raise ValueError(f"{variant} does not apply to {model}")
    torch.set_num_threads(1)
    sources = artifacts / "article_sources"
    protocol = Protocol(artifacts)
    verify_commit(sources / "peng_srl_soh", XJTU_PENG2026_COMMIT)
    verify_commit(sources / "wang_pinn4soh_full", WANG_DATA_COMMIT)
    if model in LIU:
        device = "cpu" if model == "liu_pikan_small" or parameters_only else "cuda"
        if device == "cuda" and "RECHARGE_CUDA_MEMORY_FRACTION" in os.environ:
            torch.cuda.set_per_process_memory_fraction(float(os.environ["RECHARGE_CUDA_MEMORY_FRACTION"]))
        repo = sources / "upstream_pikan"
        verify_commit(repo, AUTHOR_REFIT_COMMITS["liu"])
        classes = liu_models.load_classes(repo, device)
        if model == "liu_pikan_small":
            module = importlib.import_module(MODULE[model])
            module.device = device
            cls = module.PIKAN_small
        else:
            cls = classes[LIU[model]]
    else:
        locations = dict(wang_pinn4soh=sources / "wang_pinn4soh_full", zhao_pgkan=pgkan,
                         yohannes_pi_ekan=sources / "upstream_pi_ekan", liu_pikan_paired=sources / "upstream_pikan")
        factory, _ = paper_models.load_model_factory(model, locations[model])
    column = model + "__" + variant
    work = out / "paper_parts"
    work.mkdir(parents=True, exist_ok=True)
    if model in LIU:
        def architecture():
            return cls(SimpleNamespace(save_folder=None, log_dir=None, epochs=liu.EPOCHS,
                warmup_epochs=liu.WARMUP, warmup_lr=.002, lr=.01, final_lr=.0002, lr_F=.001,
                F_layers_num=3, F_hidden_dim=60, alpha=.7, beta=.2))
    else:
        architecture = factory
    counts = []
    for setting in ("baseline", "wide"):
        with wider_solution(model) if setting == "wide" else nullcontext():
            network = architecture()
            if model == "zhao_pgkan":
                # The upstream model registers its PDE coefficients on the first forward pass.
                network(torch.zeros((2, 17), dtype=torch.float32))
            counts.append(dict(model=model, architecture=setting,
                training_parameters=sum(p.numel() for p in network.parameters() if p.requires_grad),
                inference_parameters=sum(p.numel() for p in network.solution_u.parameters() if p.requires_grad)))
            if model in LIU:
                network.clear_logger()
            del network
    if counts[1]["inference_parameters"] <= counts[0]["inference_parameters"]:
        raise ValueError(f"{model}: intervention did not widen the predictor")
    pd.DataFrame(counts).to_csv(work / f"{model}_parameters.csv", index=False)
    if parameters_only:
        return
    for fold in range(3):
        target = work / f"{column}_f{fold}.csv.gz"
        details = work / f"{column}_f{fold}.csv"
        if target.is_file() and details.is_file():
            continue
        start = time.monotonic()
        with wider_solution(model) if variant == "wide" else nullcontext():
            if model in LIU:
                frame, record = liu_fit(protocol, model, cls, fold, variant, device)
            else:
                seen = {}
                def sample(cells, seed, epoch):
                    ids = tuple(c.cell_id for c in cells)
                    pos = paper_models.training_pairs(cells, seed + epoch - 1)
                    seen.setdefault(ids, set()).update(pos.tolist())
                    return pos
                sampler = sample if variant == "rotating_pairs" else None
                frame, info = paper_models.evaluate(protocol, model, factory, fold, SEED, pair_sampler=sampler)
                frame = frame.set_index(KEY)[[model]].rename(columns={model: "pred"})
                record = {k: info[k] for k in ("best_epoch", "stopped_epoch")}
                record["pairs_per_epoch"] = paper_models.PAIRS
                if sampler:
                    refit_names = set(info["source"])
                    record["refit_unique_pairs"] = next(len(v) for ids, v in seen.items() if set(ids) == refit_names)
        assert np.isfinite(frame.pred).all()
        frame.rename(columns={"pred": column}).sort_index().to_csv(target)
        pd.DataFrame([dict(model=model, variant=variant, fold=fold, seed=SEED, **record)]).to_csv(details, index=False)
        print(column, fold, record, "seconds", round(time.monotonic()-start, 1), flush=True)


def collect(out):
    anchor = pd.read_csv(ARCHIVE / "liu_validation.csv.gz").set_index(KEY, verify_integrity=True).sort_index()
    frames, details = [], []
    for model, variant in VARIANTS:
        column = model+"__"+variant
        parts = []
        for fold in range(3):
            stem = out / "paper_parts" / f"{column}_f{fold}"
            part = pd.read_csv(str(stem)+".csv.gz").set_index(KEY, verify_integrity=True).sort_index()
            pd.testing.assert_index_equal(part.index, anchor.index[anchor.fold == fold])
            parts.append(part[column])
            details.append(pd.read_csv(str(stem)+".csv"))
        frames.append(pd.concat(parts, verify_integrity=True).sort_index())
    final = pd.concat(frames, axis=1, verify_integrity=True)
    assert len(final) == 17559 and np.isfinite(final).all().all()
    final.to_csv(out / "paper_validation.csv.gz", compression={"method": "gzip", "mtime": 0})
    meta = pd.concat(details, ignore_index=True)
    if "refit_pairs" in meta:
        meta["pairs_per_epoch"] = meta["pairs_per_epoch"].fillna(meta.pop("refit_pairs"))
    full = meta.query("model == 'liu_pikan_opt' and variant == 'all_rows'").set_index("fold")
    meta["available_training_rows"] = meta.fold.map(full.refit_rows)
    meta["available_adjacent_pairs"] = meta.fold.map(full.refit_adjacent_pairs)
    fixed_pairs = meta.variant.eq("wide") & meta.model.isin(paper_models.MODELS)
    meta.loc[fixed_pairs, "refit_unique_pairs"] = meta.loc[fixed_pairs, "pairs_per_epoch"]
    meta["refit_unique_pairs"] = meta.refit_unique_pairs.fillna(meta.refit_adjacent_pairs)
    meta["refit_pair_coverage"] = meta.refit_unique_pairs / meta.available_adjacent_pairs
    meta["refit_minibatches_per_epoch"] = np.where(meta.model.isin(LIU),
        np.ceil(meta.refit_rows / liu_models.BATCH), np.ceil(meta.pairs_per_epoch / paper_models.BATCH)).astype(int)
    meta["refit_minibatches"] = meta.refit_minibatches_per_epoch * meta.best_epoch
    if not meta.refit_pair_coverage.between(0., 1.).all():
        raise ValueError("Invalid training-pair coverage")
    meta.to_csv(out / "paper_fits.csv", index=False)
    counts = [pd.read_csv(out / "paper_parts" / f"{n}_parameters.csv") for n in NAMES]
    pd.concat(counts, ignore_index=True).to_csv(out / "paper_parameters.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--pgkan-source", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--model", choices=NAMES)
    parser.add_argument("--variant", choices=("wide", "all_rows", "rotating_pairs"), default="wide")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--all", action="store_true", help="Run each upstream paper in an isolated Python process")
    parser.add_argument("--parameters-only", action="store_true")
    args = parser.parse_args()
    if args.all:
        if not args.artifacts:
            parser.error("--all requires --artifacts")
        for model, variant in VARIANTS:
            cmd = [sys.executable, "-m", "experiments.xjtu_capacity.paper", "--artifacts", str(args.artifacts),
                   "--model", model, "--variant", variant, "--out", str(args.out)]
            if args.pgkan_source:
                cmd.extend(["--pgkan-source", str(args.pgkan_source)])
            subprocess.run(cmd, check=True)
        collect(args.out)
    elif args.collect:
        collect(args.out)
    elif args.model and args.artifacts:
        work = args.out / "paper_parts"
        work.mkdir(parents=True, exist_ok=True)
        lock = FileLock(work / f"{args.model}__{args.variant}.lock")
        with lock:
            run_one(args.artifacts.resolve(), args.pgkan_source or args.artifacts / "article_sources/pgkan",
                    args.out, args.model, args.variant, parameters_only=args.parameters_only)
    else:
        parser.error("Pass --collect or both --artifacts and --model")
