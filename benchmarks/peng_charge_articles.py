"""Paired CBAM and SC-PINN-loss experiments on Peng's strict-online split."""
import argparse
from functools import partial
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from soh.metrics import summarize
from soh.peng.charge_attention import ChargeAttentionNet
from soh.peng.charge_consistency import ChargeConsistencyGRU, consistency_loss
from soh.peng.data import (article_archive, author_api, cell_rows, nominal_capacity,
                           read_cells, source_bounds, source_folds, split_paths, targets, training_context)
from soh.peng.protocol import locked
from soh.sequence_models import trailing_windows


MODELS = ("cnn_transformer", "cnn_cbam_transformer", "gru", "gru_direction")
BETA = {"XJTU": .2, "TJU": .05, "MIT": .02}


def windows(cells, bounds):
    low, span = bounds
    inputs = 2 * (np.concatenate([c.X for c in cells]) - low) / span - 1
    ids, _ = cell_rows(cells)
    return trailing_windows(inputs.astype(np.float32), ids)


def fit(name, source, query, context, api, nominal, seed, device, epochs, beta, validation=None,
        label_indices=None, gru_width=32):
    ids, _ = cell_rows(source)
    qids, _ = cell_rows(query)
    if set(ids) & set(qids):
        raise ValueError("Source and query batteries overlap")
    bounds = source_bounds(source)
    labels = targets(source, nominal)
    if label_indices is None:
        idx, _ = training_context(api, labels, seed, context)
    else:
        idx = label_indices
    idx = np.sort(idx)
    center, scale = labels[idx].mean(), max(labels[idx].std(), 1e-6)
    x = torch.as_tensor(windows(source, bounds)[idx], device=device)
    y = torch.as_tensor((labels[idx] - center) / scale, dtype=torch.float32, device=device)
    query_x = torch.as_tensor(windows(query, bounds), device=device)
    # Pair consecutive labelled observations only within a cell.
    paired = torch.as_tensor(np.r_[False, ids[idx][1:] == ids[idx][:-1]], device=device)
    torch.manual_seed(seed)
    network = (ChargeAttentionNet(x.shape[-1], use_cbam=name=="cnn_cbam_transformer")
               if name.startswith("cnn") else ChargeConsistencyGRU(x.shape[-1], gru_width)).to(device)
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.001)

    def predict():
        network.eval()
        with torch.inference_mode():
            return torch.cat([network(chunk) for chunk in query_x.split(512)]).cpu().numpy() * scale + center

    best_rmse, best_prediction, best_epoch = np.inf, None, 0
    for epoch in range(1, epochs + 1):
        network.train()
        for batch in torch.randperm(len(y), generator=rng, device=device).split(256):
            if name in ("gru", "gru_direction"):
                selected = batch[paired[batch]]
                all_predictions = network(x[torch.cat([batch, selected-1])])
                pred = all_predictions[:len(batch)]
                previous = all_predictions[len(batch):]
                direction = consistency_loss(pred[paired[batch]], previous, y[selected], y[selected-1])
                loss = (pred-y[batch]).square().mean() + (beta if name=="gru_direction" else 0.) * direction
            else:
                loss = (network(x[batch])-y[batch]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.)
            optimizer.step()
        if validation is not None:
            p = predict()
            rmse = np.mean([np.mean((p[mask]-truth)**2)**.5 for mask, truth in validation])
            if rmse < best_rmse:
                best_rmse, best_prediction, best_epoch = rmse, p, epoch
            if epoch-best_epoch >= 12:
                break
    if validation is None:
        return predict(), epochs
    return best_prediction, best_epoch


def nested_epochs(source, context, api, nominal, models, fit_model, max_epochs):
    """Choose epochs on labelled rows from the outer training split."""
    outer_cells, outer_rows = cell_rows(source)
    outer_indices, _ = training_context(api, targets(source, nominal), 0, context)
    allowed = pd.MultiIndex.from_arrays([outer_cells[outer_indices], outer_rows[outer_indices]])
    records = []
    for inner, (dev, tune) in enumerate(source_folds(source)):
        dev_keys = pd.MultiIndex.from_arrays(cell_rows(dev))
        use_dev = np.flatnonzero(dev_keys.isin(allowed))
        cells, rows = cell_rows(tune)
        use_tune = pd.MultiIndex.from_arrays([cells, rows]).isin(allowed)
        if len(use_dev) + int(use_tune.sum()) != len(allowed):
            raise ValueError("Inner split does not match the outer training context")
        if not len(use_dev) or set(cells[use_tune]) != set(cells):
            raise ValueError("Inner split has a battery without labelled cycles")
        observed = targets(tune, nominal)
        masks = [(cells == name) & use_tune for name in sorted(set(cells))]
        evaluation = [(mask, observed[mask]) for mask in masks]
        for model in models:
            _, epoch = fit_model(model, dev, tune, None, seed=0, epochs=max_epochs,
                                 validation=evaluation, label_indices=use_dev)
            records.append(dict(inner_fold=inner, model=model, epoch=epoch, train_rows=len(use_dev),
                                validation_rows=int(use_tune.sum()), train_cells=[c.cell_id for c in dev],
                                validation_cells=[c.cell_id for c in tune]))
    plan = {m: int(np.median([r["epoch"] for r in records if r["model"] == m])) for m in models}
    return plan, records


def select_epochs(train, folds, nominal, models, fit_model, max_epochs, output, archive, nested_api=None):
    epochs = {m:[] for m in models}
    validation_results = []
    nested_record = []
    for i, ((source, valid), context) in enumerate(zip(source_folds(train), folds, strict=True)):
        if [c.cell_id for c in source] != context["source"] or [c.cell_id for c in valid] != context["valid"]:
            raise ValueError("Published validation folds differ")
        ids, rows = cell_rows(valid)
        fold_predictions = {}
        validation = None
        if nested_api is None:
            y = targets(valid, nominal)
            masks = [ids==cell for cell in np.unique(ids)]
            validation = [(mask,y[mask]) for mask in masks]
            budget = dict.fromkeys(models, max_epochs)
        else:
            budget, details = nested_epochs(source, context, nested_api, nominal, models, fit_model, max_epochs)
            nested_record.append(dict(outer_fold=i, train_cells=context["source"], validation_cells=context["valid"],
                                      context_sha256=context["sample_sha256"], epochs=budget, inner=details))
        for m in models:
            p, epoch = fit_model(m, source, valid, context, seed=0, epochs=budget[m], validation=validation)
            epochs[m].append(epoch)
            fold_predictions[m] = p
        y = targets(valid, nominal)
        for m,p in fold_predictions.items():
            _, detail = summarize(ids, y, p)
            validation_results.append(detail.assign(fold=i, model=m, epoch=epochs[m][-1]))
        if archive:
            np.savez_compressed(archive/f"fold_{i}.npz", cell=ids, original_row=rows, target=y, **fold_predictions)
        print(f"{output.name} validation fold {i+1} completed", flush=True)
    plan = {m:int(np.median(v)) for m,v in epochs.items()}
    if nested_record:
        locked(output/"inner_folds.json", nested_record)
    locked(output/"refit_epochs.json", plan)
    pd.concat(validation_results).to_csv(output/"validation_cells.csv", index=False)


def score_test(train, test, contexts, nominal, plan, fit_model, output, archive):
    ids, rows = cell_rows(test)
    cells = []
    for seed in range(5):
        forecasts = {m:fit_model(m, train, test, contexts[str(seed)], seed=seed, epochs=n)[0]
                     for m, n in plan.items()}
        truth = targets(test, nominal)
        if archive:
            np.savez_compressed(archive/f"test_{seed}.npz", cell=ids, original_row=rows, target=truth, **forecasts)
        for m,p in forecasts.items():
            _, detail = summarize(ids, truth, p)
            cells.append(detail.assign(seed=seed, model=m))
        print(f"{output.name} test seed {seed} completed", flush=True)
    by_cell = pd.concat(cells)
    by_cell.to_csv(output/"test_cells.csv", index=False)
    scores = by_cell.groupby(["model","seed"])[["rmse_pp","mape_pct"]].mean().groupby("model").median()
    scores.to_csv(output/"test.csv")
    print(scores)


def run(args, group):
    output = args.output / group
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "test" and not (output/"refit_epochs.json").is_file():
        raise FileNotFoundError(f"Run validation first to select epochs for {group}")
    archive = args.predictions / group if args.predictions else None
    if archive:
        archive.mkdir(parents=True, exist_ok=True)
    api = author_api((args.sources/"peng_srl_soh").resolve())
    reference = args.reference / group
    if args.nested_epochs and args.stage == "validation":
        # Derive the validation roster from out-of-fold predictions without reading test data.
        index = pd.read_csv(reference/"oof_predictions.csv.gz", usecols=["cell","original_row"])
        rows = index.groupby("cell").original_row
        roster = dict(unit=group, rows_kept=rows.size().to_dict(), first_record_index=rows.min().to_dict(),
                      per_cell={})
    else:
        roster = article_archive(args.sources/"peng_srl_soh")[0][group]
    dataset, batch = next((d,b) for g,d,b in api.data.FIT_UNITS if g == group)
    train_paths, test_paths = split_paths(args.sources/"wang_pinn4soh_full/data", dataset, batch, roster, api)
    train = read_cells(train_paths, roster, api)
    nominal = nominal_capacity(dataset, batch, api)
    models = MODELS if dataset in BETA else MODELS[:-1]
    if args.attention_only:
        models = MODELS[:2]
    beta = BETA.get(dataset, 0.)
    protocol = dict(group=group, models=models, max_epochs=args.epochs,
           window=10, raw_features=16, padding="repeat first observation of this cell",
           pair="previous labelled record within training cell", beta=beta, patience=12,
           val_seed=0, test_seeds=list(range(5)), batch_size=256, lr=.001, device=args.device,
           deterministic=True, torch_version=str(torch.__version__),
           validation="battery-macro RMSE", refit_epochs="median of three best validation epochs")
    if args.nested_epochs:
        protocol["outer_epoch_selection"] = "median of three inner battery folds, outer labelled context only"
    locked(output/"protocol.json", protocol)
    fit_model = partial(fit, api=api, nominal=nominal, device=args.device, beta=beta)
    if args.stage in ("validation","all"):
        folds = json.loads((reference/"selection.json").read_bytes())["folds"]
        select_epochs(train, folds, nominal, models, fit_model, args.epochs, output, archive,
                      nested_api=api if args.nested_epochs else None)
    if args.stage in ("test","all"):
        plan = json.loads((output/"refit_epochs.json").read_bytes())
        if set(plan) != set(models) or any(type(n) is not int or not 1 <= n <= args.epochs for n in plan.values()):
            raise ValueError(f"Invalid validation epoch counts for {group}")
        contexts = json.loads((reference/"contexts.json").read_bytes())
        test = read_cells(test_paths, roster, api)
        score_test(train, test, contexts, nominal, {m: plan[m] for m in models}, fit_model, output, archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sources","reference","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    groups = parser.add_mutually_exclusive_group()
    groups.add_argument("--groups", nargs="+", default=["XJTU-2C"])
    groups.add_argument("--all-groups", action="store_true", help="Use every group listed by Peng.")
    parser.add_argument("--attention-only", action="store_true",
                        help="Train the paired CNN–Transformer models used by the online blend.")
    parser.add_argument("--nested-epochs", action="store_true",
                        help="Choose the epoch inside the training cells of each validation fold.")
    parser.add_argument("--predictions", type=Path, help="Optional directory for cycle-level forecasts.")
    parser.add_argument("--stage", choices=("validation","test","all"), default="all",
                        help="Select epochs on development cells, score test cells with frozen epochs, or run both.")
    parser.add_argument("--device", choices=["cpu","cuda","auto"], default="cuda")
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    if args.all_groups:
        api = author_api((args.sources/"peng_srl_soh").resolve())
        args.groups = [name for name, _, _ in api.data.FIT_UNITS]
    for group in args.groups:
        run(args, group)
