"""Fit Liu's pooled online XJTU networks, including the two-input XJTU Var2 ablation."""

import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from experiments.xjtu_pooled.protocol import KEY, NOMINAL_AH, Protocol, flatten
from soh.constants import AUTHOR_REFIT_COMMITS, XJTU_PENG2026_COMMIT
from soh.cycle_data import sha256, verify_commit
from soh.metrics import pooled_scores, summarize
from soh.peng import liu_models
from soh.peng.data import WANG_DATA_COMMIT, cell_rows, targets, training_context
from soh.peng.protocol import locked


MODELS = ("PIKAN_opt", "PIKAN_medium", "PINN_opt")
EPOCHS, WARMUP, PATIENCE = 200, 30, 20
RESULTS = Path(__file__).parent / "results"


def model_scores(oof, test, models):
    rows = []
    for group, dev in oof.groupby(level="group"):
        part = test.xs(group, level="group")
        for name in models:
            model = "liu_" + name.lower()
            val_rmse, val_mape = pooled_scores(dev.target, dev[model])
            per_seed = [summarize(part.index.get_level_values("cell"), part.target,
                                  part[f"{model}__s{s}"])[0] for s in range(5)]
            rows.append(dict(group=group, model=model, val_rmse_pp=val_rmse, val_mape_pct=val_mape,
                             test_rmse_pp=np.median([s["macro_rmse_pp"] for s in per_seed]),
                             test_mape_pct=np.median([s["macro_mape_pct"] for s in per_seed])))
    return pd.DataFrame(rows)


def epoch_summary(protocol, cache, models):
    rows = []
    stages = [(fold, 42) for fold in range(3)] + [(None, seed) for seed in range(5)]
    for fold, seed in stages:
        split_name = "test" if fold is None else f"fold{fold}"
        job = cache / f"{split_name}_seed{seed}"
        split = json.loads((job / "split.json").read_bytes())
        source = flatten(protocol.split(fold)[0])
        indices, context = training_context(protocol.api, targets(source, NOMINAL_AH), seed, split)
        cells, offsets = cell_rows(source)
        fit = indices[np.isin(cells[indices], split["fit_cells"])]
        if len(fit) != split["fit_rows"]:
            raise ValueError("Inner training sample changed")
        # Only adjacent rows from the same cell count as pairs.
        use = np.zeros(len(cells), dtype=bool)
        use[fit] = True
        consecutive = (use[:-1] & use[1:] & (cells[:-1] == cells[1:]) & (np.diff(offsets) == 1)).sum()
        for name in models:
            model = "liu_" + name.lower()
            score = json.loads((job / f"{model}.json").read_bytes())
            if score["best_epoch"] != int(np.argmin(score["curve_rmse_pp"])) + 1:
                raise ValueError("Inconsistent selected epoch")
            rows.append(dict(stage=split_name, fold=fold, seed=seed, model=model,
                             best_epoch=score["best_epoch"], stopped_epoch=score["stopped_epoch"],
                             best_inner_rmse_pp=score["best_rmse_pp"], fit_rows=len(fit),
                             stop_rows=split["stop_rows"], refit_rows=context["rows"],
                             fit_adjacent_pairs=consecutive, refit_adjacent_pairs=split["adjacent_train_pairs"],
                             fit_indices_sha256=hashlib.sha256(np.asarray(fit, dtype="<i8").tobytes()).hexdigest(),
                             refit_indices_sha256=context["sample_sha256"], stop_cells="|".join(split["stop_cells"])))
    return pd.DataFrame(rows)


def run_split(protocol, cache, classes, fold, seed, *, models=MODELS, device="cuda"):
    source, query = map(flatten, protocol.split(fold))
    stage = "test" if fold is None else f"fold{fold}"
    job = cache / f"{stage}_seed{seed}"
    job.mkdir(parents=True, exist_ok=True)
    _, context = training_context(protocol.api, targets(source, NOMINAL_AH), seed)
    data = liu_models.matrices(source, query, protocol.api, NOMINAL_AH, seed, context, device)
    stop, stop_y, stop_ids, split = liu_models.stopping_data(source, protocol.api, NOMINAL_AH, seed, context, device)
    if set(split["fit_cells"]) & set(split["stop_cells"]):
        raise ValueError("An inner stopping cell is used for gradient updates")
    frame = protocol.rows(query).set_index(KEY, verify_integrity=True)
    if set(frame.index.get_level_values("cell")) & (set(split["fit_cells"]) | set(split["stop_cells"])):
        raise ValueError("An outer query cell is used in training")
    if data[0].shape[1] != 17 or len(data[0]) != context["rows"]:
        raise ValueError("Unexpected author input size or training context")
    locked(job / "split.json", dict(**split, **context, seed=seed, fold=fold,
           query_cells=[c.cell_id for c in query],
           adjacent_train_pairs=int((data[2] != torch.arange(len(data[0]), device=device)).sum())))
    for name in models:
        col = "liu_" + name.lower()
        fit_data, stop_data = data, stop
        if name == "PIKAN_small":
            # The author's Notebooks/XJTU_Dataloader.ipynb specifies Var2 in this order.
            columns = [list(protocol.api.data.FEATURE_COLS).index("CV charge time"), 16]
            def reduced(batch):
                x, y, neighbor, q = batch
                return x[:, columns], y, neighbor, q[:, columns]
            fit_data, stop_data = reduced(data), reduced(stop)
        epochs_file, values_file = job / f"{col}.json", job / f"{col}.npy"
        start = time.monotonic()
        if not epochs_file.exists():
            epochs = liu_models.fit_predict(name, classes[name], stop_data, seed, device, EPOCHS, WARMUP,
                                            monitor=(stop_y, stop_ids, PATIENCE))
            locked(epochs_file, epochs)
        best = json.loads(epochs_file.read_bytes())["best_epoch"]
        if not values_file.exists():
            pred = liu_models.fit_predict(name, classes[name], fit_data, seed, device, EPOCHS, WARMUP, limit=best)
            tmp = values_file.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.save(stream, pred, allow_pickle=False)
            tmp.replace(values_file)
        pred = np.load(values_file, allow_pickle=False)
        if pred.shape != (len(frame),) or not np.isfinite(pred).all():
            raise ValueError(f"Invalid cached {name} forecast")
        # Cast before CSV export so float32 predictions round-trip exactly.
        frame[col] = pred.astype(np.float64)
        print(stage, seed, name, "best_epoch", best, "seconds", round(time.monotonic() - start, 1), flush=True)
    # Read held-out labels only after all models have predicted.
    frame["target"] = targets(query, NOMINAL_AH)
    return frame.sort_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--suite", choices=["liu", "small"], default="liu")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    sources = args.artifacts.resolve() / "article_sources"
    commits = {"upstream_pikan": AUTHOR_REFIT_COMMITS["liu"], "peng_srl_soh": XJTU_PENG2026_COMMIT,
               "wang_pinn4soh_full": WANG_DATA_COMMIT}
    for directory, commit in commits.items():
        verify_commit(sources / directory, commit)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The fixed protocol uses CUDA")
    torch.set_num_threads(2)
    device = torch.cuda.get_device_name() if args.device == "cuda" else "cpu"
    small = args.suite == "small"
    models = ("PIKAN_small",) if small else MODELS
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / f"{args.suite}_cache"
    features = ("CV charge time (train-scaled) + observed cycle index / 200" if small
                else "16 raw train-scaled charge aggregates + observed cycle index / 200")
    regime = ("pooled, no protocol indicator: official input widths 2 and 4 are fixed" if small
              else "pooled, no protocol indicator: official input widths 17 and 34 are fixed")
    locked(args.output / f"{args.suite}_protocol.json", dict(commits=commits, adapter_sha256=sha256(Path(liu_models.__file__)),
           models=models, features=features, regimes=regime,
           context="Peng uniform train-only sample of at most 2048 pooled cycles without replacement",
           epochs=EPOCHS, warmup=WARMUP, patience=PATIENCE, batch_size=liu_models.BATCH,
           stopping="inner battery-macro RMSE; then refit the source context to the selected epoch",
           fold_seed=42, test_seeds=list(range(5)), device=device, torch_version=str(torch.__version__)))
    protocol = Protocol(args.artifacts)
    classes = liu_models.load_classes(sources / "upstream_pikan", args.device)
    if small:
        module = importlib.import_module("Model.PIKAN_small")
        module.device = args.device
        classes["PIKAN_small"] = module.PIKAN_small
    with patch.object(liu_models, "PHYSICS", liu_models.PHYSICS | set(models)):
        export(protocol, cache, classes, args, models)


def export(protocol, cache, classes, args, models):
    folds = []
    for fold in range(3):
        folds.append(run_split(protocol, cache, classes, fold, 42, models=models, device=args.device).assign(fold=fold))
    oof = pd.concat(folds, verify_integrity=True).sort_index()
    reference = protocol.rows(flatten(protocol.development)).set_index(KEY).sort_index()
    pd.testing.assert_index_equal(oof.index, reference.index)
    np.testing.assert_array_equal(oof.fold, oof.index.get_level_values("cell").map(protocol.fold_of))
    gzip = {"method": "gzip", "mtime": 0}
    columns = ["liu_" + name.lower() for name in models]
    oof = oof[["fold", "target", *columns]]
    oof.to_csv(args.output / f"{args.suite}_validation.csv.gz", compression=gzip)
    test = None
    for seed in range(5):
        frame = run_split(protocol, cache, classes, None, seed, models=models, device=args.device)
        if test is None:
            test = frame[["target"]].copy()
        pd.testing.assert_series_equal(test.target, frame.target)
        test = test.join(frame.drop(columns="target").add_suffix(f"__s{seed}"), validate="one_to_one")
    test.to_csv(args.output / f"{args.suite}_test.csv.gz", compression=gzip)
    model_scores(oof, test, models).to_csv(args.output / f"{args.suite}_models.csv", index=False)
    epoch_summary(protocol, cache, models).to_csv(args.output / f"{args.suite}_epochs.csv", index=False)


if __name__ == "__main__":
    main()
