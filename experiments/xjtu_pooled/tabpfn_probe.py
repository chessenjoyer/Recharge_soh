"""Frozen TabPFN v3 comparison on Peng raw features, three OOF folds and five test seeds."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNRegressor

from experiments.xjtu_pooled.protocol import GROUPS, KEY, MODES, NOMINAL_AH, Protocol, flatten
from soh.constants import PROCESSED_RESULTS, TABPFN_ESTIMATORS, TABPFN_V3_CHECKPOINT, TABPFN_V3_SHA256
from soh.cycle_data import sha256
from soh.metrics import pooled_scores, summarize
from soh.peng.data import build_features, source_bounds, targets, training_context
from soh.peng.evaluation import predict_fixed_batches


SEEDS = range(5)
CHUNK = 256


def train_and_predict(protocol, source, query, mode, checkpoint, seed, expected):
    if {cell.cell_id for cell in source} & {cell.cell_id for cell in query}:
        raise ValueError("A test cell appears in the source context")
    bounds = source_bounds(source)
    labels = targets(source, NOMINAL_AH)
    indices, context = training_context(protocol.api, labels, seed, expected)

    def features(cells):
        x = build_features(cells, *bounds, ("raw",), protocol.api, age_last=False)["raw"]
        if x.shape[1] != 17:
            raise ValueError("Expected 16 raw features and the scaled cycle index")
        if mode == "pooled_tagged":
            groups = np.repeat([protocol.group_of[c.cell_id] for c in cells], [len(c.rows) for c in cells])
            x = np.column_stack((x, groups[:, None] == GROUPS))
        return x

    context_x = features(source)[indices]
    model = TabPFNRegressor(model_path=checkpoint, device="cuda", random_state=seed,
                            n_estimators=TABPFN_ESTIMATORS, fit_mode="fit_with_cache",
                            ignore_pretraining_limits=True)
    model.fit(context_x, labels[indices])
    filler = context_x[np.arange(CHUNK) % len(context_x)]
    parts = []
    for cell in query:
        estimates, delta = predict_fixed_batches(model, features([cell]), filler, audit=True)
        frame = protocol.rows([cell]).set_index(KEY)
        parts.append(frame.assign(pred=estimates, max_neighbor_delta=delta))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return pd.concat(parts, verify_integrity=True).sort_index(), context


def evaluate(protocol, artifacts, checkpoint, fold, seed):
    development, heldout = protocol.split(fold)
    truth = pd.concat([protocol.rows(cells).assign(target=targets(cells, NOMINAL_AH))
                       for cells in heldout.values()]).set_index(KEY, verify_integrity=True).sort_index()
    rows = []
    pooled_context = None
    predictions = truth.copy()
    for mode in MODES:
        batches = [(g, development[g], heldout[g]) for g in GROUPS] if mode == "separate" else [
            ("all", flatten(development), flatten(heldout))]
        pieces = []
        for label, src, query in batches:
            expected = None
            manifest = artifacts / "soh_peng_full_20261201" / label / "contexts.json"
            if fold is None and mode == "separate" and manifest.is_file():
                expected = json.loads(manifest.read_bytes())[str(seed)]
            part, context = train_and_predict(protocol, src, query, mode, checkpoint, seed, expected)
            if mode.startswith("pooled"):
                if pooled_context is not None and context != pooled_context:
                    raise ValueError("Different training contexts in the two pooled arms")
                pooled_context = context
            for group, group_data in part.groupby(level="group"):
                ids = group_data.index
                stats, _ = summarize(ids.get_level_values("cell"), truth.loc[ids, "target"], group_data.pred)
                record = dict(group=group, mode=mode, seed=seed, n_features=23 if mode == "pooled_tagged" else 17,
                                 context_rows=context["rows"], context_sha256=context["sample_sha256"],
                                 cells=ids.get_level_values("cell").nunique(), cycles=len(ids),
                                 rmse_pp=stats["macro_rmse_pp"], mape_pct=stats["macro_mape_pct"],
                                 max_neighbor_delta_soh=group_data.max_neighbor_delta.max())
                archive = artifacts / "soh_peng_tabviews_fixed_dec01" / f"{group}_predictions.csv.gz"
                if fold is None and mode == "separate" and archive.is_file():
                    old = pd.read_csv(archive, usecols=["seed", "cell", "original_row", "raw", "target"])
                    old = old.loc[old.seed == seed].assign(group=group).set_index(KEY, verify_integrity=True).sort_index()
                    pd.testing.assert_index_equal(ids, old.index)
                    np.testing.assert_allclose(old.target, truth.loc[ids, "target"], rtol=0, atol=1e-7)
                    record["max_archive_delta_soh"] = (group_data.pred - old.raw).abs().max()
                rows.append(record)
            pieces.append(part.pred)
        series = pd.concat(pieces, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(series.index, truth.index)
        predictions[mode] = series
    return pd.DataFrame(rows), predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--stage", choices=("all", "validation"), default="all")
    args = parser.parse_args()
    artifacts = args.artifacts.resolve()
    checkpoint = artifacts / "article_sources/tabpfn_v3" / TABPFN_V3_CHECKPOINT
    if not torch.cuda.is_available() or sha256(checkpoint) != TABPFN_V3_SHA256:
        raise RuntimeError("The fixed GPU protocol requires CUDA and the local TabPFN v3 default checkpoint")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = Protocol(artifacts)
    audits, oof = [], []
    for fold in range(3):
        print(f"OOF fold {fold}", flush=True)
        records, preds = evaluate(protocol, artifacts, checkpoint, fold, 42)
        audits.append(records.assign(fold=fold))
        oof.append(preds.assign(fold=fold))
    dev = pd.concat(oof, verify_integrity=True).sort_index()
    expected = protocol.rows(flatten(protocol.development)).set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(dev.index, expected.index)
    np.testing.assert_array_equal(dev.fold, dev.index.get_level_values("cell").map(protocol.fold_of))
    dev.to_csv(args.output / "tabpfn_validation_predictions.csv.gz", compression={"method": "gzip", "mtime": 0})
    if args.stage == "validation":
        return
    validation = []
    for group, part in dev.groupby(level="group"):
        for mode in MODES:
            rmse, mape = pooled_scores(part.target, part[mode])
            validation.append(dict(group=group, mode=mode, val_rmse_pp=rmse, val_mape_pct=mape,
                                   val_rows=len(part)))
    keys, metrics = ["group", "mode"], ["rmse_pp", "mape_pct"]
    val = pd.DataFrame(validation).set_index(keys)
    val["max_oof_neighbor_delta_soh"] = pd.concat(audits).groupby(keys).max_neighbor_delta_soh.max()
    seed_scores, output = [], None
    for seed in SEEDS:
        print(f"Test seed {seed}", flush=True)
        records, preds = evaluate(protocol, artifacts, checkpoint, None, seed)
        seed_scores.append(records)
        if output is None:
            output = preds[["target"]].copy()
        pd.testing.assert_series_equal(output.target, preds.target)
        output = output.join(preds[list(MODES)].add_suffix(f"__s{seed}"), validate="one_to_one")
    by_seed = pd.concat(seed_scores, ignore_index=True)
    by_seed.to_csv(args.output / "tabpfn_by_seed.csv", index=False)
    output.to_csv(args.output / "tabpfn_predictions.csv.gz", compression={"method": "gzip", "mtime": 0})
    units = by_seed.groupby(keys)
    medians = units[metrics].median().add_prefix("test_")
    medians = medians.join(val, validate="one_to_one")
    medians["max_test_neighbor_delta_soh"] = units.max_neighbor_delta_soh.max()
    medians.to_csv(args.output / "tabpfn_probe.csv")
    compare = medians.loc[(slice(None), "pooled_tagged"), :].droplevel("mode").copy()
    archive = pd.read_csv(PROCESSED_RESULTS / "peng_online_selection/comparison.csv").set_index("group")
    compare.join(archive[["paper_model", "paper_rmse_pp", "test_selected_rmse_pp", "test_selected_mape_pct"]]
                 .rename(columns={"test_selected_rmse_pp": "recharge_rmse_pp",
                                  "test_selected_mape_pct": "recharge_mape_pct"}),
                 validate="one_to_one").to_csv(args.output / "tabpfn_reference.csv")


if __name__ == "__main__":
    main()
