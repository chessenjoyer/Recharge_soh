"""Estimate the error difference between ensembles by paired bootstrap over test cells."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.xjtu_pooled.paired import METRICS
from experiments.xjtu_pooled.protocol import GROUPS, KEY
from soh.metrics import pooled_scores


def intervals(frame, comparison, draws=4000, seed=42):
    if frame.duplicated(KEY).any() or frame[KEY].isna().any().any():
        raise ValueError("Duplicated or missing test cycle")
    if frame.cell.nunique() != 13 or set(frame.group) != set(GROUPS) or frame.groupby("cell").group.nunique().max() != 1:
        raise ValueError("Expected 13 distinct XJTU batteries from the six Peng groups")
    table = comparison.set_index("group", verify_integrity=True).loc[list(GROUPS)]
    rng = np.random.default_rng(seed)
    modes = ("mixed", "control")
    scores = np.zeros((draws + 1, len(modes), len(METRICS)))
    for group in GROUPS:
        part = frame.loc[frame.group == group]
        # Axes are cell, seed, method and metric. Resample whole cells.
        per_cell = np.array([[[pooled_scores(x.target, x[f"{mode}__s{s}"]) for mode in modes]
                              for s in range(5)] for _, x in part.groupby("cell", sort=True)])
        n = len(per_cell)
        sampled = np.vstack((np.arange(n), rng.integers(n, size=(draws, n))))
        # Use row zero to check the median across seeds on the original test cells.
        group_scores = np.median(per_cell[sampled].mean(axis=1), axis=1)
        for i, prefix in enumerate(("test", "no_physics")):
            expected = table.loc[group, [f"{prefix}_{m}" for m in METRICS]].to_numpy(dtype=float)
            np.testing.assert_allclose(group_scores[0, i], expected, atol=1e-8, rtol=0.)
        scores += group_scores / len(GROUPS)
    delta = scores[:, 0] - scores[:, 1]
    low, high = np.quantile(delta[1:], [.025, .975], axis=0)
    return pd.DataFrame(dict(metric=METRICS, mixed=scores[0, 0], control=scores[0, 1],
                             mixed_minus_control=delta[0], lower_95=low, upper_95=high,
                             test_batteries=13, groups=len(GROUPS), seeds=5, draws=draws, bootstrap_seed=seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    result = intervals(pd.read_csv(args.results / "blend_test.csv.gz"), pd.read_csv(args.results / "comparison.csv"))
    result.to_csv(args.results / "physics_gain_intervals.csv", index=False)
    print(result.to_string(index=False))
