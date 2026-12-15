"""Fit wider causal filters and join their out-of-fold predictions with those of TabPFN."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import KEY, Protocol, flatten
from experiments.xjtu_pooled_physics import filters


def train(artifacts, cache, scale):
    protocol = Protocol(artifacts)
    previous = Path(filters.__file__).parent / "results/filters_validation.csv.gz"
    original = pd.read_csv(previous).set_index(KEY, verify_integrity=True).sort_index()
    logs = []
    frames = []
    hidden = (20 * scale, 12 * scale)
    for k in range(3):
        source, query = map(flatten, protocol.split(k))
        idx = protocol.rows(query).set_index(KEY, verify_integrity=True).index
        # Keep the cross-fitted CatBoost anchors at depth 5 when varying filter width.
        layer = filters.estimate(protocol, source, query, 42, logs, f"fold{k}", hidden=hidden)
        np.testing.assert_array_equal(original.loc[layer.index, "fold"], k)
        np.testing.assert_allclose(layer.pop(filters.BASE), original.loc[layer.index, filters.BASE], rtol=0, atol=1e-10)
        layer = layer.add_suffix(f"__{hidden[0]}x{hidden[1]}")
        if scale == 2:
            features = filters.anchor_design(*protocol.design(source, query, tagged=True))
            for depth in (7, 9):
                anchor = filters.fit_anchor(*features, 42, depth=depth)
                layer[f"filter_catboost__d{depth}"] = pd.Series(anchor, index=idx)
        frames.append(layer)
        print(f"Finished filters and anchors for fold {k}", flush=True)
    result = pd.concat(frames, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(result.index, original.index)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Nonfinite filter predictions")
    cache.mkdir(parents=True, exist_ok=True)
    stem = "filters" if scale == 2 else f"filters_x{scale}"
    result.to_csv(cache / (stem + ".csv.gz"), compression={"method": "gzip", "mtime": 0})
    (cache / (stem + ".json")).write_text(json.dumps(logs, indent=2), encoding="utf-8")


def join(cache, output):
    variants = ("filters", "filters_x4", "tabpfn__2048_ctx_e4",
                "tabpfn__4096_ctx_e2", "tabpfn__all_ctx_e2")
    files = [cache / f"{stem}.csv.gz" for stem in variants]
    frames = [pd.read_csv(p).set_index(KEY, verify_integrity=True).sort_index()
              for p in files]
    for f in frames[1:]:
        pd.testing.assert_index_equal(frames[0].index, f.index)
    out = pd.concat(frames, axis=1, verify_integrity=True)
    if len(out) != 17559 or not np.isfinite(out.to_numpy()).all():
        raise ValueError("Incomplete OOF table")
    output.mkdir(parents=True, exist_ok=True)
    out.to_csv(output / "filters_tab_validation.csv.gz", compression={"method": "gzip", "mtime": 0})
    audit = {}
    for path in files:
        record = path.with_suffix("").with_suffix(".json")
        audit[record.stem] = json.loads(record.read_bytes())
    (output / "filters_tab_protocol.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent/"results")
    parser.add_argument("--stage", choices=("fit", "join"), required=True)
    parser.add_argument("--width-scale", type=int, choices=(2, 4), default=2)
    args = parser.parse_args()
    if args.stage == "fit":
        if args.artifacts is None:
            parser.error("The fit stage requires --artifacts")
        torch.set_num_threads(1)
        with threadpool_limits(limits=2):
            train(args.artifacts, args.cache, args.width_scale)
    else:
        join(args.cache, args.output)
