"""Rebuild pooled validation metrics for the single-model pools on Zhao and archived Liu splits."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.constants import LIU_CHECKOUT, PROCESSED_RESULTS, SOH_ARCHITECTURES
from soh.matched_validation import oof_score
from soh.metrics import pooled_scores as pooled, summarize
from soh.soh_models import pinned_kan


def score_group(folder):
    artifacts, group = folder.parents[1], folder.name
    configs = {spec.name: spec for spec in SOH_ARCHITECTURES}
    kan = pinned_kan(artifacts / LIU_CHECKOUT)
    is_zhao = folder.parent.name == "soh_pgkan_neural_blends_dec01"
    base = "full_20261201_pgkan_online_cpu" if is_zhao and group in ("TJU", "XJTU") else "soh_matched_modes_full_dec01"
    reference = pd.read_csv(artifacts / base / group / "online/validation_ranking.csv").set_index("model")
    plan = json.loads((folder / "blend.json").read_bytes())
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        valid, _ = oof_score(artifacts, group, folder, is_zhao, plan, kan,
                             additional={k: configs[k] for k in reference.index})
    keep = np.isfinite(valid.target) & valid.target.gt(0)
    y = valid.loc[keep, "target"].to_numpy()
    scores = []
    for name in [*reference.index, *plan["widths"]]:
        prediction = valid.loc[keep, name].to_numpy()
        archived_diff = np.nan
        if name in reference.index:
            prior = reference.loc[name, ["macro_rmse_pp", "macro_mape_pct"]]
            macro, _ = summarize(valid.loc[keep, "cell"].to_numpy(), y, prediction)
            measured = [macro["macro_rmse_pp"], macro["macro_mape_pct"]]
            archived_diff = max(abs(prior.to_numpy(float) - measured))
        rmse, mape = pooled(y, prediction)
        scores.append(dict(model=name, validation_rmse_pp=rmse, validation_mape_pct=mape,
                           validation_rows=len(y), validation_cells=valid.loc[keep,"cell"].nunique(),
                           archive_macro_max_delta=archived_diff))
    return scores


def build(artifacts, output, workers):
    tasks = {}
    comparisons = pd.read_csv(PROCESSED_RESULTS / "online_neural_blends/comparisons.csv")
    for row in comparisons[comparisons.protocol.str.startswith(("Liu PIKAN (", "Zhao"))].itertuples():
        group = row.group
        folder = artifacts / "soh_liu_matched_neural_dec01" / group
        if row.protocol.startswith("Zhao") or not folder.is_dir():
            folder = artifacts / "soh_pgkan_neural_blends_dec01" / group
        tasks.setdefault(folder, []).append(row.protocol)
    cache = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(score_group, folder): folder for folder in tasks}
        for job in as_completed(futures):
            folder = futures[job]
            cache[folder] = job.result()
            print(f"{len(cache)}/{len(tasks)} {folder.name}", flush=True)
    data = pd.DataFrame(dict(protocol=protocol, group=folder.name, **scores)
                        for folder, titles in tasks.items() for protocol in titles for scores in cache[folder])
    if data.duplicated(["protocol", "group", "model"]).any() or not data.groupby(["protocol","group"]).size().eq(15).all():
        raise ValueError("Missing or repeated validation candidate")
    data.to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "selections/matched_single_validation.csv")
    parser.add_argument("--workers", type=int, default=2, help="Independent CPU workers; two compute threads per process.")
    options = parser.parse_args()
    build(options.artifacts.resolve(), options.output, options.workers)
