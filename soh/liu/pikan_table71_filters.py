"""Choose a causal PIKAN filter by both errors on XJTU B1 validation cells."""
import json

import numpy as np
import pandas as pd

from soh.liu.pikan_table71 import aggregate, author_metric_audit
from soh.xjtu.xjtu_b1_cellwise_upgrade import filtered
from soh.constants import ARTIFACTS as ART, LIU_OUT as OUT, TABLE71_FILTERS_POLICIES as POLICIES


def apply_filter(meta, prediction, policy):
    if policy == "none":
        return np.asarray(prediction, dtype=float).copy()
    if policy.startswith("mean"):
        return filtered(meta, prediction, int(policy[-1]), 0)
    if policy.startswith("linear"):
        return filtered(meta, prediction, int(policy[-1]), 1)
    series = meta.assign(prediction=prediction).groupby("cell", sort=False).prediction
    if policy.startswith("median"):
        return series.transform(lambda x: x.rolling(int(policy[-1]), min_periods=int(policy[-1])).median().fillna(x)).to_numpy()
    if policy.startswith("ema"):
        return series.transform(lambda x: x.ewm(alpha=int(policy[-2:]) / 100, adjust=False).mean()).to_numpy()
    coefficients = np.array([.15, .25, .60])
    return series.transform(lambda x: x.rolling(3).apply(lambda v: v @ coefficients, raw=True).fillna(x)).to_numpy()


def run():
    development = pd.read_csv(ART / "xjtu_b1_pikan_smoothing/oof_predictions.csv")
    input_scores = development["PIKAN 10-checkpoint ensemble"].to_numpy()
    validation = pd.DataFrame([dict(policy=name, **aggregate(development, apply_filter(development, input_scores, name)))
                               for name in POLICIES])
    measures = validation[["macro_rmse", "macro_mape"]]
    ratio = measures / measures.min()
    validation = validation.assign(joint_ratio=ratio.max(axis=1), joint_mean=ratio.mean(axis=1))
    validation = validation.sort_values(["joint_ratio", "joint_mean"]).reset_index(drop=True)
    selection = validation.iloc[0].to_dict()
    validation.to_csv(OUT / "joint_filter_validation.csv", index=False)
    (OUT / "joint_filter_selection.json").write_text(json.dumps(dict(
        chosen=selection, validation="Same six XJTU 2C held-out-cell PIKAN folds",
        applied="Same policy for all eleven groups",
    ), indent=2), encoding="utf-8")
    raw = pd.read_csv(OUT / "test_predictions.csv")
    paired = pd.read_csv(OUT / "metrics.csv")
    published = pd.read_csv(OUT / "published_table71.csv")
    outputs, per_row = [], []
    for (dataset, group), part in raw.groupby(["dataset", "group"], sort=False):
        part = part.reset_index(drop=True)
        p = apply_filter(part, part.raw.to_numpy(), selection["policy"])
        result = aggregate(part, p)
        result.update(author_metric_audit(dataset, part.target.to_numpy(dtype=np.float32), p))
        reference = paired.loc[paired.dataset.eq(dataset) & paired.group.eq(group)
                               & paired.method.eq("published_checkpoint")].iloc[0]
        sub = published.loc[published.dataset.eq(dataset) & published.group.eq(group)]
        best_mape = sub.loc[sub.metric.eq("MAPE"), "converted_value"].min()
        best_rmse = sub.loc[sub.metric.eq("RMSE"), "converted_value"].min()
        outputs.append(dict(dataset=dataset, group=group, filter=selection["policy"], **result,
                            paired_both_better=result["rmse"] < reference.rmse and result["mape"] < reference.mape,
                            macro_both_better=result["macro_rmse"] < reference.macro_rmse
                            and result["macro_mape"] < reference.macro_mape,
                            author_below_table_both=result["author_rmse"] < best_rmse and result["author_mape"] < best_mape))
        per_row.append(part.assign(joint_filter=p))
    table = pd.DataFrame(outputs)
    table.to_csv(OUT / "joint_filter_metrics.csv", index=False)
    pd.concat(per_row, ignore_index=True).to_csv(OUT / "joint_filter_predictions.csv", index=False)
    local = pd.read_csv(ART / "xjtu_b1_pikan_smoothing/predictions.csv")
    anchor = local["PIKAN 10-checkpoint ensemble"].to_numpy()
    local_scores = [
        dict(method="local ensemble without smoothing", **aggregate(local, anchor)),
        dict(method="local ensemble with three-cycle mean", **aggregate(local, local["smoothed PIKAN"].to_numpy())),
        dict(method=f"local ensemble with {selection['policy']}",
             **aggregate(local, apply_filter(local, anchor, selection["policy"]))),
    ]
    for row in local_scores:
        row.update(test_rows=len(local), test_cells=local.cell.nunique())
    pd.DataFrame(local_scores).to_csv(OUT / "local_xjtu_b1_ensemble.csv", index=False)
    print("Chosen on development cells:", selection["policy"], flush=True)
    print(table[["dataset", "group", "rmse", "mape", "author_rmse", "author_mape",
                 "paired_both_better", "author_below_table_both"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
