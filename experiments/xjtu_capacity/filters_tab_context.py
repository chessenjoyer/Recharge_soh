"""Extend the labeled context of the frozen pooled TabPFN on development folds only."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tabpfn import TabPFNRegressor

from experiments.xjtu_pooled.protocol import GROUPS, KEY, NOMINAL_AH, Protocol, flatten
from experiments.xjtu_pooled.tabpfn_probe import CHUNK
from soh.constants import TABPFN_ESTIMATORS, TABPFN_V3_CHECKPOINT, TABPFN_V3_SHA256
from soh.cycle_data import sha256
from soh.peng.data import build_features, source_bounds, targets, training_context
from soh.peng.evaluation import predict_fixed_batches


def forecast(protocol, checkpoint, fold, size, estimators):
    source, held = map(flatten, protocol.split(fold))
    if {cell.cell_id for cell in source} & {cell.cell_id for cell in held}:
        raise ValueError("A validation battery appears in the source")
    bounds = source_bounds(source)
    labels = targets(source, NOMINAL_AH)
    original, _ = training_context(protocol.api, labels, 42)
    requested = size or len(labels)
    if not len(original) <= requested <= len(labels):
        raise ValueError(f"Context size {requested} is outside the available nested range")
    additional = np.setdiff1d(np.arange(len(labels)), original)
    ordered = np.r_[original, np.random.default_rng(42).permutation(additional)]
    indices = ordered[:requested]
    if len(np.unique(indices)) != len(indices) or not np.isin(original, indices).all():
        raise ValueError("The extended context must contain each original training row once")

    def features(cells):
        x = build_features(cells, *bounds, ("raw",), protocol.api, age_last=False)["raw"]
        regime = np.repeat([protocol.group_of[c.cell_id] for c in cells], [len(c.rows) for c in cells])
        return np.column_stack((x, regime[:, None] == GROUPS))

    context = features(source)[indices]
    model = TabPFNRegressor(model_path=checkpoint, device="cuda", random_state=42,
                            n_estimators=estimators, fit_mode="fit_with_cache", ignore_pretraining_limits=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    model.fit(context, labels[indices])
    if model.inference_config_.SUBSAMPLE_SAMPLES is not None:
        raise ValueError("The checkpoint would subsample the labeled context")
    pieces, delta = [], 0.
    for cell in held:
        pred, d = predict_fixed_batches(model, features([cell]), context[:CHUNK], audit=True)
        pieces.append(protocol.rows([cell]).set_index(KEY).assign(pred=pred))
        delta = max(d, delta)
    if delta > 1e-5:
        raise ValueError(f"TabPFN changed with neighboring queries: {delta}")
    audit = dict(fold=fold, rows=len(indices), estimators=estimators,
                 sample_sha256=hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest(),
                 peak_gpu_mib=torch.cuda.max_memory_reserved() / 2**20, seconds=time.monotonic()-start,
                 max_neighbor_delta=delta)
    print(audit, flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return pd.concat(pieces, verify_integrity=True).sort_index().pred, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=4096, help="Zero uses all source rows of each fold")
    parser.add_argument("--estimators", type=int, default=TABPFN_ESTIMATORS)
    args = parser.parse_args()
    checkpoint = args.artifacts / "article_sources/tabpfn_v3" / TABPFN_V3_CHECKPOINT
    if sha256(checkpoint) != TABPFN_V3_SHA256 or not torch.cuda.is_available():
        raise RuntimeError("The fixed TabPFN v3 GPU checkpoint is required")
    torch.set_num_threads(2)
    data = Protocol(args.artifacts)
    key = f"tabpfn__{'all' if args.rows == 0 else args.rows}_ctx_e{args.estimators}"
    args.output.mkdir(parents=True, exist_ok=True)
    parts, audits = [], []
    for k in range(3):
        print(f"{key} fold {k}", flush=True)
        frame, report = forecast(data, checkpoint, k, args.rows, args.estimators)
        parts.append(frame)
        audits.append(report)
    pred = pd.concat(parts, verify_integrity=True).sort_index().rename(key)
    expected = data.rows(flatten(data.development)).set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(pred.index, expected.index)
    if len(pred) != 17559 or not np.isfinite(pred).all():
        raise ValueError("Incomplete OOF predictions")
    if args.rows == 2048 and args.estimators == TABPFN_ESTIMATORS:
        archive = Path(__file__).parents[1] / "xjtu_pooled/results/tabpfn_validation_predictions.csv.gz"
        baseline = pd.read_csv(archive).set_index(KEY, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(pred.index, baseline.index)
        np.testing.assert_allclose(pred, baseline.pooled_tagged, rtol=0, atol=1e-6)
    pred.to_csv(args.output / (key + ".csv.gz"), compression={"method": "gzip", "mtime": 0})
    (args.output / (key + ".json")).write_text(json.dumps(audits, indent=2), encoding="utf-8")
