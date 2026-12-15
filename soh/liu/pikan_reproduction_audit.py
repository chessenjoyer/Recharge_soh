"""Separate released PIKAN weights, preprocessing, and locally retrained models."""

import hashlib
import json
import subprocess

import numpy as np
import pandas as pd
import torch

from soh.liu.pikan_author_honest_blends import causal_scale, offline_minmax
from soh.liu.pikan_table71 import author_metric_audit, cell_files, predict, read_profile
from soh.liu.pikan_table71_challengers import make_reader
from recharge_baseline.pikan_catboost import author_module
from soh.constants import (
    AUTHOR_HONEST_BLENDS_OUT as BLENDS,
    CAUSAL_BLEND_SEARCH_SIGNALS as SIGNALS,
    LIU_COHORTS as COHORTS,
    LIU_COMMIT as COMMIT,
    LIU_OUT as TABLE,
    LIU_REPO as REPO,
    REPRODUCTION_AUDIT_OUT as OUT,
    TABLE71_BLENDS_NAMES as NAMES,
)


def observations(paths, nominal):
    frames, matrices = [], []
    for path in paths:
        raw = pd.read_csv(path, usecols=[*SIGNALS, "capacity"])
        cycle = np.arange(len(raw))
        cell = path.relative_to(REPO / "Data").as_posix()
        frames.append(pd.DataFrame(dict(cell=cell, cycle=cycle, target=(raw.capacity / nominal).astype(np.float32))))
        signals = raw.loc[:, list(SIGNALS)].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
        matrices.append(np.column_stack([signals, cycle.astype(np.float32)]))
    return pd.concat(frames, ignore_index=True), np.concatenate(matrices)


def benchmark(published, dataset, group):
    subset = published.loc[published.dataset.eq(dataset) & published.group.eq(group)]
    entries = subset.pivot(index="model", columns="metric", values="converted_value")
    return {"table_ours": entries.loc["PIKAN (ours)"], "table_medium": entries.loc["PIKAN (medium)"],
            "table_minima": entries.min()}


def audit():
    actual = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise ValueError(f"Pinned checkout mismatch: {actual}")
    torch.set_num_threads(3)
    reader = make_reader()
    author = author_module()
    reference = pd.read_csv(TABLE / "test_predictions.csv")
    paper = pd.read_csv(TABLE / "published_table71.csv")
    latest = pd.read_csv(BLENDS / "selected_pikan_blends.csv")
    records, checks = [], {}
    for label, (dataset, batch, group, nominal) in zip(NAMES, COHORTS, strict=True):
        train_paths, test_paths = cell_files(dataset, batch, group)
        assert set(train_paths).isdisjoint(test_paths)
        checkpoint = REPO / f"pretrained_models/PIKAN/model_{dataset if batch is None else f'{dataset}_{batch}'}.pth"
        checks[label] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        model = author.Solution_u().eval()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["solution_u"], strict=True)
        parts = [read_profile(reader, path, nominal) for path in test_paths]
        x = np.concatenate([values[:-1, :-1] for values, _ in parts])
        frames = pd.concat([meta for _, meta in parts], ignore_index=True)
        expected = reference.loc[reference.dataset.eq(dataset) & reference.group.eq(group)].reset_index(drop=True)
        assert frames[["cell", "cycle", "next_cycle"]].equals(expected[["cell", "cycle", "next_cycle"]])
        y = frames.target.to_numpy(dtype=np.float32)
        np.testing.assert_array_equal(y, expected.target.to_numpy(dtype=np.float32))
        native = predict(model, x).astype(float)
        np.testing.assert_allclose(native, expected.raw.to_numpy(), rtol=0, atol=1e-6)
        held, raw = observations(test_paths, nominal)
        idx = pd.MultiIndex.from_frame(held[["cell", "cycle"]]).get_indexer(pd.MultiIndex.from_frame(frames[["cell", "cycle"]]))
        assert (idx >= 0).all()
        np.testing.assert_array_equal(held.target.to_numpy(dtype=np.float32)[idx], y)
        complete_profile_x = offline_minmax(held, raw)[idx]
        train, train_x = observations(train_paths, nominal)
        valid = np.isfinite(train.target) & train.target.gt(0) & np.isfinite(train_x[:, :-1]).any(axis=1)
        _, causal_x = causal_scale(train_x[valid], raw[idx])

        def add(method, rmse, mape, **info):
            records.append(dict(label=label, dataset=dataset, group=group, method=method,
                                rmse_pp=float(rmse), mape_pct=float(mape), matched_rows=len(frames), **info))

        for method, scores in benchmark(paper, dataset, group).items():
            add(method, scores.RMSE, scores.MAPE)
        for method, z, forecast in (("released_opt_original_loader", x, native),
                                    ("released_opt_our_offline_transform", complete_profile_x, predict(model, complete_profile_x)),
                                    ("released_opt_our_causal_transform", causal_x, predict(model, causal_x))):
            score = author_metric_audit(dataset, y, forecast.astype(float))
            add(method, score["author_rmse"], score["author_mape"],
                mean_absolute_input_change=float(np.mean(np.abs(x - z))),
                max_absolute_prediction_change=float(np.max(np.abs(native - forecast))))
        pair = latest.query("label == @label and recipe_type == 'author_pikan_only'")
        assert set(pair.track) == {"causal", "offline"}
        for row in pair.itertuples():
            add(f"local_retrained_medium_{row.track}", row.author_rmse, row.author_mape,
                locally_selected_configuration=row.model_set)
    result = pd.DataFrame(records)
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "checkpoint_comparison.csv", index=False)
    provenance = dict(upstream_commit=COMMIT, checkpoint_sha256=checks,
                      released_model="PIKAN_opt, loaded with strict state-dict matching into the authors' Solution_u",
                      original_loader="Published retrospective protocol; the original 3-sigma row filter sees capacity. Used here for forensic reproduction only.",
                      transformed_controls="The same released weights with different input preprocessing; these are diagnostic forward passes, without refitting.",
                      local_models="PIKAN_medium architecture retrained on disjoint-cell folds, with our causal or offline feature preprocessing.")
    (OUT / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    table = result.pivot(index="label", columns="method", values=["rmse_pp", "mape_pct"]).loc[list(NAMES)]
    print(table.round(5).to_string(), flush=True)


if __name__ == "__main__":
    audit()
