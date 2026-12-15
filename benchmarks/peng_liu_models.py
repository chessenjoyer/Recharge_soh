"""Train all eight Table 7.1 models on Peng and evaluate a validation-locked blend."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from soh.blend_selection import cell_bagged_weights, mix, validation_score
from soh.constants import AUTHOR_REFIT_COMMITS, MAX_ENSEMBLE_MODELS, PROCESSED_RESULTS, XJTU_PENG2026_COMMIT
from soh.cycle_data import verify_commit
from soh.metrics import summarize
from soh.peng.data import author_api, read_cells, source_folds, WANG_DATA_COMMIT
from soh.peng import liu_models
from soh.peng.liu_models import NAMES, fit_predict, load_classes, matrices, stopping_data
from soh.peng.protocol import locked
from soh.peng.ensemble import component_count
from soh.peng.run_data import load_groups, row_index


def empty(*args):
    return {}


def predictions(folder, classes, source, query, group, seed, manifest, device, epochs, warmup, patience):
    folder.mkdir(exist_ok=True, parents=True)
    data = matrices(source, query, group.api, group.nominal, seed, manifest, device)
    if patience:
        inner, labels, cell_ids, split = stopping_data(source, group.api, group.nominal, seed, manifest, device)
        locked(folder/"stopping_split.json", split)
    locked(folder/"context.json", dict(sample_sha256=manifest["sample_sha256"], seed=seed,
           source=[c.cell_id for c in source], query=[c.cell_id for c in query], rows=len(data[0]),
           query_rows=len(data[3]), adjacent_pairs=int((data[2] != torch.arange(len(data[0]), device=device)).sum())))
    result = pd.DataFrame(index=row_index(query))
    for name in NAMES:
        path = folder / f"{name}.npy"
        if path.exists():
            result[name] = np.load(path, allow_pickle=False)
            continue

        start = time.monotonic()
        best_epoch = epochs
        if patience:
            record = folder / f"{name}_epochs.json"
            if not record.exists():
                selection = fit_predict(name, classes[name], inner, seed, device, epochs, warmup,
                                        monitor=(labels, cell_ids, patience))
                locked(record, selection)
            best_epoch = json.loads(record.read_bytes())["best_epoch"]

        values = fit_predict(name, classes[name], data, seed, device, epochs, warmup, limit=best_epoch)
        temp = path.with_suffix(".tmp")
        with temp.open("wb") as file:
            np.save(file, values)
        temp.replace(path)
        result[name] = values
        print(folder.parent.name, folder.name, name, "epoch", best_epoch,
              "seconds", round(time.monotonic() - start, 1), flush=True)
    if not np.isfinite(result).all().all():
        raise ValueError("Invalid forecast cache")
    return result


def select(frame, incumbent):
    ids = frame.index.get_level_values("cell").to_numpy()
    y = frame.target.to_numpy()
    options = [incumbent, *[{k: 1.} for k in NAMES]]
    for pool in (list(NAMES), [*incumbent, *NAMES]):
        w = cell_bagged_weights(frame[pool], y, ids)
        weights = {k: float(v) for k,v in zip(pool,w,strict=True) if v > 0}
        if component_count(weights) <= MAX_ENSEMBLE_MODELS:
            options.append(weights)
        else:
            for k in weights:
                options.append({n:v/(1-weights[k]) for n,v in weights.items() if n != k})
    costs = [float(validation_score(ids, y, mix(frame, w))) for w in options]
    i = int(np.argmin(costs))
    return dict(weights=options[i], validation_score=costs[i], incumbent_score=costs[0])


def validate(group, folder, classes, device, epochs, warmup, patience):
    old = group.original["weights"]
    frame = group.validation_frame(old, empty)
    parts = []
    for i, ((source, valid), manifest) in enumerate(zip(source_folds(group.train), group.folds, strict=True)):
        if [c.cell_id for c in valid] != manifest["valid"] or [c.cell_id for c in source] != manifest["source"]:
            raise ValueError("Invalid battery fold")
        parts.append(predictions(folder/f"fold{i}", classes, source, valid, group, 0, manifest, device, epochs, warmup, patience))
    data = pd.concat(parts, verify_integrity=True).loc[frame.index]
    frame = frame.join(data, validate="one_to_one")
    plan = select(frame, old)
    locked(folder/"weights.json", plan)
    return plan


def evaluate(group, folder, classes, device, plan, epochs, warmup, patience):
    cells = read_cells(group.test_paths, group.roster, group.api)
    contexts = json.loads((group.reference/"contexts.json").read_bytes())
    old = group.original["weights"]
    rows = []
    for seed, frame, reference in group.test_frames(old, empty):
        pred = predictions(folder/f"seed{seed}", classes, group.train, cells, group, seed, contexts[str(seed)], device, epochs, warmup, patience)
        if not pred.index.equals(frame.index):
            raise ValueError("Different held-out rows")
        frame = frame.join(pred, validate="one_to_one")
        frame["current"] = mix(frame, old)
        np.testing.assert_allclose(frame.current, reference, rtol=0, atol=3e-7)
        frame["extended"] = mix(frame, plan["weights"])
        for name in (*NAMES, "current", "extended"):
            metrics, _ = summarize(frame.index.get_level_values("cell").to_numpy(),
                                   frame.target.to_numpy(), frame[name].to_numpy())
            rows.append(dict(group=group.name, seed=seed, model=name, **metrics))
    return rows


def run_group(job):
    root, out, device, epochs, warmup, patience, name, plan = job
    torch.set_num_threads(2)
    classes = load_classes(root/"article_sources/upstream_pikan", device)
    group = next(load_groups(root, [name]))
    if plan is None:
        return validate(group, out/name, classes, device, epochs, warmup, patience)
    return evaluate(group, out/name, classes, device, plan, epochs, warmup, patience)


def write_comparison(out, records, plans):
    """Compare median seed errors to the previously published Peng and incumbent results."""
    metrics = pd.DataFrame(records).groupby(["group","model"])[["macro_rmse_pp","macro_mape_pct"]].median()
    metrics.to_csv(out/"models.csv")
    ref = pd.read_csv(PROCESSED_RESULTS/"online_neural_blends/comparisons.csv")
    ref = ref.loc[ref.protocol == "Peng · online"].set_index("group")
    result = ref[["author_model","author_paper_rmse","author_rmse","author_mape","rows"]].copy()
    for name in ("current","extended"):
        values = metrics.xs(name,level="model").reindex(result.index)
        result[[name+"_rmse",name+"_mape"]] = values.to_numpy()
    np.testing.assert_allclose(result[["current_rmse","current_mape"]], ref[["our_rmse","our_mape"]], atol=3e-6,rtol=0)
    result["weights"] = [json.dumps(plans[k]["weights"],sort_keys=True) for k in result.index]
    result.to_csv(out/"comparison.csv")
    print(result.drop(columns="weights").round(4).to_string(),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda", choices=("cpu","cuda"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--warmup-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=20, help="Epochs without improvement; 0 replays fixed-budget runs.")
    parser.add_argument("--jobs", type=int, default=1, help="Train disjoint battery groups in separate processes.")
    args = parser.parse_args()
    if not 0 < args.warmup_epochs < args.epochs:
        parser.error("Expected 0 < warmup-epochs < epochs.")
    if args.patience < 0 or args.jobs < 1:
        parser.error("Expected nonnegative patience and at least one worker.")
    root = args.artifacts.resolve()
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    sources = root/"article_sources"
    liu = sources/"upstream_pikan"
    verify_commit(liu, AUTHOR_REFIT_COMMITS["liu"])
    verify_commit(sources/"wang_pinn4soh_full", WANG_DATA_COMMIT)
    verify_commit(sources/"peng_srl_soh", XJTU_PENG2026_COMMIT)
    locked(out/"protocol.json", dict(liu=AUTHOR_REFIT_COMMITS["liu"], epochs=args.epochs, warmup_epochs=args.warmup_epochs, models=NAMES,
           device=args.device, patience=args.patience, stopping_metric="cell_macro_rmse_pp" if args.patience else None,
           seed_validation=0, test_seeds=list(range(5)),
           model_code=hashlib.sha256(Path(liu_models.__file__).read_bytes()).hexdigest()))
    names = [unit for unit, _, _ in author_api(sources/"peng_srl_soh").data.FIT_UNITS]
    if len(set(names)) != 11:
        raise ValueError("Expected all 11 groups before scoring")
    base = (root, out, args.device, args.epochs, args.warmup_epochs, args.patience)
    records = []
    with (ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else nullcontext()) as pool:
        launch = pool.map if pool else map
        plans = dict(zip(names, launch(run_group, [(*base, name, None) for name in names]), strict=True))
        locked(out/"weights.json", plans)
        for scores in launch(run_group, [(*base, name, plans[name]) for name in names]):
            records.extend(scores)
            pd.DataFrame(records).to_csv(out/"by_seed.csv", index=False)
    write_comparison(out, records, plans)



if __name__ == "__main__":
    main()
