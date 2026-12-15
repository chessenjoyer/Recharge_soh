"""Re-run Peng et al. (2026) Table 10 on XJTU and compare source-only tuning."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits
import torch

from soh.constants import (
    BENCHMARK_THREADS,
    SOH_ARCHITECTURES,
    SOH_MODES,
    TABPFN_V3_CHECKPOINT,
    XJTU_PENG2026_COMMIT,
    XJTU_PENG2026_BENCHMARK_ARCHIVES as ARCHIVES,
    XJTU_PENG2026_BENCHMARK_AUTHOR as AUTHOR,
    XJTU_PENG2026_BENCHMARK_CSV_ROOT as CSV_ROOT,
    XJTU_PENG2026_BENCHMARK_OUT as OUT,
    XJTU_PENG2026_BENCHMARK_SEEDS as SEEDS,
    XJTU_PENG2026_BENCHMARK_XJTU_BATCHES as XJTU_BATCHES,
)
from soh.peng.data import author_api
from soh.cycle_data import verify_commit
from soh.soh_models import fit_model, fit_tabpfn


def configs():
    for view in ("raw", "history"):
        for depth in (3, 5):
            yield f"CatBoost {view} d{depth}", view, lambda seed, depth=depth: CatBoostRegressor(
                depth=depth, iterations=550, learning_rate=0.045, random_seed=seed,
                thread_count=3, verbose=False, allow_writing_files=False)
        for leaves in (7, 15):
            yield f"HistGB {view} l{leaves}", view, lambda seed, leaves=leaves: HistGradientBoostingRegressor(
                max_leaf_nodes=leaves, max_iter=250, learning_rate=0.05, l2_regularization=0.2,
                random_state=seed, early_stopping=False)
    for alpha in (1, 25, 250):
        yield f"Quadratic Ridge raw a{alpha}", "raw", lambda seed, alpha=alpha: make_pipeline(
            StandardScaler(), PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(), Ridge(alpha=alpha))


def matrices(train, evaluate_cells, view, author=None, mode="online"):
    author = author or author_api()
    normalization, cycle = ("source", "scaled200") if mode == "online" else ("author_minmax", "author_minmax")
    normal = author.data.normalize_cells([*train, *evaluate_cells], normalization, source_cells=train)
    return author.assemble(train, normal, view, cycle), author.assemble(evaluate_cells, normal, view, cycle)


def candidate_predict(train, evaluate_cells, view, build, seed):
    author = author_api()
    (x, y, _), (u, z, ids) = matrices(train, evaluate_cells, view)
    x, y = author.subsample(x, y, author.context_cap, seed)
    model = build(seed).fit(x, y)
    return pd.DataFrame(dict(cell=ids, target=z, prediction=np.clip(model.predict(u), 0.0, 1.2)))


def score(frame):
    error = frame.prediction - frame.target
    values = frame.assign(se=error ** 2, ae=error.abs(), ape=error.abs() / frame.target)
    cells = values.groupby("cell")[["se", "ae", "ape"]].mean()
    return dict(rmse=float(np.sqrt(cells.se).mean() * 100), mae=float(cells.ae.mean() * 100),
                mape=float(cells.ape.mean() * 100), worst_rmse=float(np.sqrt(cells.se).max() * 100))


def run(batch, published):
    author = author_api()
    unit = author.data.load_fit_unit("XJTU", batch, reader="strict_online")
    source, test = unit.train_cells, unit.test_cells
    if len(source) < 3 or len(test) < 2:
        raise ValueError(f"Missing original train/test cells for {batch}")
    if not all(np.isfinite(c.y).all() and (c.y > 0).all() for c in unit.cells):
        raise ValueError(f"Invalid published label in {batch}")
    table, predictions = [], []
    for template, views in (("gbdt", ("raw", "srl", "history")), ("ridge", ("raw", "srl"))):
        for view in views:
            name = f"Peng {template} {view}"
            for seed in SEEDS:
                result = author.evaluate(unit, view, template, seed, "source", author.context_cap)
                (x, y, _), (u, z, ids) = matrices(source, test, view)
                x, y = author.subsample(x, y, author.context_cap, seed)
                pred = author.models[template](x, y, u, seed)
                frame = pd.DataFrame(dict(cell=ids, target=z, prediction=pred))
                scores = score(frame)
                if abs(scores["rmse"] / 100 - result["rmse_cell_macro"]) > 1e-10:
                    raise ValueError(f"Local scoring disagrees with the author function: {batch} {name}")
                table.append(dict(batch=batch, model=name, seed=seed, **scores))
                predictions.append(frame.assign(batch=batch, model=name, seed=seed))
            got = np.median([r["rmse"] for r in table if r["model"] == name])
            expected = 100 * published[unit.unit_id][f"{template}|{view}"]["median"]
            print(f"{batch} {name}: {got:.4f} vs published {expected:.4f}; delta {got - expected:+.5f} pp", flush=True)

    folds = list(GroupKFold(3).split(np.arange(len(source)), groups=[c.cell_id for c in source]))
    tuned = []
    for name, view, build in configs():
        dev = pd.concat([candidate_predict([source[i] for i in fit], [source[i] for i in val], view, build, 42)
                         for fit, val in folds], ignore_index=True)
        tuned.append((score(dev)["rmse"], name, view, build, dev))
    tuned.sort(key=lambda row: row[0])
    kept = []
    for candidate in tuned:
        family = candidate[1].split()[0]
        if family not in {row[1].split()[0] for row in kept}:
            kept.append(candidate)
    a, b = tuned[:2]
    if not a[-1][["cell", "target"]].equals(b[-1][["cell", "target"]]):
        raise ValueError("Candidate validation rows differ")
    weight = min(np.linspace(0, 1, 11), key=lambda w: score(
        a[-1].assign(prediction=w * a[-1].prediction + (1 - w) * b[-1].prediction))["rmse"])
    (OUT / f"selection_{batch}.json").write_text(json.dumps({
        "train": [c.cell_id for c in source], "test": [c.cell_id for c in test],
        "test_rows": {c.cell_id: len(c.y) for c in test},
        "validation": "GroupKFold(3) within source; select by mean per-cell RMSE",
        "validation_models": {row[1]: row[0] for row in tuned},
        "validation_winner": a[1], "blend": [a[1], b[1]], "weight_on_first": weight,
    }, indent=2), encoding="utf-8")
    for seed in SEEDS:
        fitted = {name: candidate_predict(source, test, view, build, seed)
                  for _, name, view, build, _ in kept + [b]}
        first, second = fitted[a[1]], fitted[b[1]]
        used = {row[1]: fitted[row[1]] for row in kept}
        used["Validation blend"] = first.assign(prediction=weight * first.prediction + (1 - weight) * second.prediction)
        for name, part in used.items():
            table.append(dict(batch=batch, model=name, seed=seed, **score(part)))
            predictions.append(part.assign(batch=batch, model=name, seed=seed))
    print(f"{batch} model selected by validation: {a[1]}", flush=True)
    return pd.DataFrame(table), pd.concat(predictions, ignore_index=True)


def matched_tabpfn(author, batch, view, checkpoint, mode):
    unit = author.data.load_fit_unit("XJTU", batch, reader="strict_online")
    (x, y, train_ids), (u, z, test_ids) = matrices(unit.train_cells, unit.test_cells, view, author, mode)
    if not (np.isfinite(y).all() and np.isfinite(z).all() and (y > 0).all() and (z > 0).all()):
        raise ValueError(f"Invalid published target in {batch}")
    raw_rows = np.concatenate([cell.record_index for cell in unit.test_cells])
    definition = next(config for config in SOH_ARCHITECTURES if config.family == "histgb")
    table, predictions = [], []
    for seed in SEEDS:
        # Subsample the row keys with the authors' function, then give every model that context.
        ids, _ = author.subsample(np.arange(len(y)), y, author.context_cap, seed)
        model = fit_model(definition, x[ids], y[ids], train_ids[ids], epochs=1, seed=seed, device=None, kan=None)
        estimates = {
            "TabPFN v3": fit_tabpfn(x[ids], y[ids], seed, checkpoint).predict(u),
            "Peng HistGB": author.models["gbdt"](x[ids], y[ids], u, seed),
            "ReCharge HistGB": model.predict(u),
        }
        for name, prediction in estimates.items():
            frame = pd.DataFrame(dict(cell=test_ids, original_row=raw_rows, target=z, prediction=prediction))
            table.append(dict(batch=batch, view=view, seed=seed, model=name, train_rows=len(ids),
                              test_cells=len(unit.test_cells), test_rows=len(z), **score(frame)))
            predictions.append(frame.assign(batch=batch, view=view, seed=seed, model=name))
        print(f"{batch} / {view} / seed {seed}: {len(ids)} shared training rows, {len(z)} test rows", flush=True)
    return pd.DataFrame(table), pd.concat(predictions, ignore_index=True)


def data_hashes(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root / "XJTU data").glob("*.csv"))}


def run_matched(args):
    checkpoint = args.tabpfn_checkpoint.resolve()
    if not checkpoint.is_file() or checkpoint.name != TABPFN_V3_CHECKPOINT:
        raise ValueError(f"Expected the local {TABPFN_V3_CHECKPOINT}")
    source = args.author.resolve()
    verify_commit(source, XJTU_PENG2026_COMMIT)
    author = author_api(source)
    author.data.DATA_ROOT = args.data.resolve()
    records = json.loads((source / "results/battery/bexp60_strict_tabpfn_cpu_summary.json").read_bytes())["per_unit"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with checkpoint.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    (output / "protocol.json").write_text(json.dumps({
        "peng_commit": XJTU_PENG2026_COMMIT,
        "checkpoint_sha256": checkpoint_sha256,
        "csv_sha256": data_hashes(author.data.DATA_ROOT),
        "batches": args.batches,
        "views": args.views,
        "mode": args.mode,
        "seeds": list(SEEDS),
        "context_cap": author.context_cap,
        "reader": "strict_online",
        "metric": "Median over seeds of the mean per-battery errors; MAPE divides by measured SoH",
    }, indent=2) + "\n", encoding="utf-8")
    torch.set_num_threads(BENCHMARK_THREADS)
    tables = []
    with threadpool_limits(limits=BENCHMARK_THREADS):
        for batch in args.batches:
            for view in args.views:
                table, trace = matched_tabpfn(author, batch, view, checkpoint, args.mode)
                table.to_csv(output / f"{batch}_{view}_per_seed.csv", index=False)
                trace.to_csv(output / f"{batch}_{view}_predictions.csv", index=False)
                tables.append(table)
    keys = ["batch", "view", "model", "train_rows", "test_cells", "test_rows"]
    columns = ["rmse", "mape"]
    summary = pd.concat(tables, ignore_index=True).groupby(keys, as_index=False, sort=False)[columns].median()
    summary.insert(1, "mode", args.mode)
    if args.mode == "online":
        summary["peng_archive_tabpfn_rmse_pp"] = [100 * records[f"XJTU-{b}"][v]["median"] for b, v in
                                                zip(summary.batch, summary.view, strict=True)]
    summary.rename(columns={"rmse": "median_macro_rmse_pp", "mape": "median_macro_mape_pct"}, inplace=True)
    summary.to_csv(output / "matched_summary.csv", index=False)
    print(summary.round(5).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=CSV_ROOT)
    parser.add_argument("--batches", nargs="+", choices=XJTU_BATCHES, default=XJTU_BATCHES)
    parser.add_argument("--author", type=Path, default=AUTHOR, help="Pinned Peng checkout for the matched TabPFN run")
    parser.add_argument("--views", nargs="+", choices=("raw", "srl", "history"), default=("raw",))
    parser.add_argument("--mode", choices=SOH_MODES, default="online", help="Feature availability for the matched run")
    parser.add_argument("--tabpfn-checkpoint", type=Path, help="Evaluate three models on the exact Peng protocol")
    parser.add_argument("--output", type=Path, help="New output directory for the matched TabPFN run")
    args = parser.parse_args()
    if args.tabpfn_checkpoint:
        if args.output is None:
            parser.error("--tabpfn-checkpoint requires --output.")
        run_matched(args)
        return
    author = author_api()
    author.data.DATA_ROOT = args.data.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    published = json.loads((ARCHIVES / "bexp56_strict_rerun_summary.json").read_text(encoding="utf-8"))["per_unit"]
    tabpfn = json.loads((ARCHIVES / "bexp60_strict_tabpfn_cpu_summary.json").read_text(encoding="utf-8"))
    batch_results = [run(batch, published) for batch in args.batches]
    per_seed = pd.concat([r[0] for r in batch_results], ignore_index=True)
    per_seed.to_csv(OUT / "metrics_per_seed.csv", index=False)
    pd.concat([r[1] for r in batch_results], ignore_index=True).to_csv(OUT / "predictions.csv", index=False)
    summary = per_seed.groupby(["batch", "model"], as_index=False)[["rmse", "mae", "mape", "worst_rmse"]].median()
    summary = summary.sort_values(["batch", "rmse"])
    summary.to_csv(OUT / "metrics.csv", index=False)
    input_hashes = data_hashes(author.data.DATA_ROOT)
    (OUT / "protocol.json").write_text(json.dumps({
        "author_code": "https://github.com/13927/srl-battery-soh/tree/27306249f439c68c06bdd0f6a8f9fb23cda8aa7b",
        "target": "released capacity / 2.0 Ah",
        "reader": "strict_online", "cycle": "retained index / 200",
        "source_rows_per_seed": author.context_cap, "seeds": list(SEEDS),
        "test_metric": "median across seeds of the mean per-cell RMSE",
        "published_comparison": {k: v for k, v in published.items() if k.startswith("XJTU-")},
        "published_tabpfn": tabpfn,
        "csv_sha256": input_hashes,
    }, indent=2), encoding="utf-8")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
