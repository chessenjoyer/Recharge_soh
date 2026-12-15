"""Reproduce the released ensemble and report Peng's paired test scores."""

import numpy as np
import pandas as pd

from soh.blend_selection import mix
from soh.constants import PROCESSED_RESULTS
from soh.peng.charge_reference import postprocess
from soh.peng.ensemble import component_count
from soh.peng.evaluation import paired_intervals
from soh.peng.history import KEY


METRICS = ["rmse_pp", "mape_pct"]
RELEASE = PROCESSED_RESULTS / "peng_cnn_blend"


def signals(frame, recipe):
    weights = recipe["weights"]
    if component_count(weights) != recipe["model_count"] or recipe["model_count"] > 5:
        raise ValueError("Invalid source ensemble")
    members = frame.loc[:, list(weights)]
    estimate = postprocess(mix(members, weights), members, recipe["postprocessing"])
    cells, rows = (members.index.get_level_values(k).to_numpy() for k in KEY)
    return estimate, members.to_numpy(), np.array(list(weights.values())), cells, rows


def save_scores(details, out):
    detail = pd.concat(details, ignore_index=True)
    detail.to_csv(out / "test_cells.csv", index=False)
    seeds = detail.groupby(["group", "seed", "model"])[METRICS].mean()
    if len(seeds) != 11 * 5 * 2:
        raise ValueError("Incomplete test runs")
    seeds.to_csv(out / "by_seed.csv")
    grouped = seeds.groupby(["group", "model"]).median().unstack()
    grouped.columns = [f"test_{model}_{metric}" for metric, model in grouped.columns]
    article = pd.read_csv(PROCESSED_RESULTS / "selections/published_peng.csv").set_index("group")
    out_frame = pd.read_csv(out / "validation_summary.csv").set_index("group").join(grouped)
    out_frame.join(article[["model", "rmse_pp"]].add_prefix("peng_")).to_csv(out / "comparison.csv")
    paired_intervals(detail.rename(columns={"group": "unit"}), models=("selected",),
                     reference="current").to_csv(out / "paired_intervals.csv", index=False)
