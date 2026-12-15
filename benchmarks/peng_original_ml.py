"""Run Peng's original strict-online Ridge and GBDT evaluator on its published cells."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.metrics import summarize
from soh.constants import XJTU_PENG2026_COMMIT
from soh.cycle_data import verify_commit
from soh.peng.data import WANG_DATA_COMMIT, author_api


def run(source, data, output):
    verify_commit(source, XJTU_PENG2026_COMMIT)
    verify_commit(data.parent, WANG_DATA_COMMIT)
    api = author_api(source.resolve())
    api.data.DATA_ROOT = data.resolve()
    archive = source / "results/battery/bexp56_strict_rerun.jsonl"
    records = pd.DataFrame([json.loads(line) for line in archive.read_text(encoding="utf8").splitlines()])
    output.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, dataset, batch in api.data.FIT_UNITS:
        unit = api.data.load_fit_unit(dataset, batch, reader="strict_online")
        archived = records[records.unit == name]
        source_order = list(archived.iloc[0].rows_kept)
        test = set(archived.iloc[0].per_cell)
        current = {c.cell_id: c for c in unit.cells}
        if set(source_order) != set(current):
            raise ValueError(f"{name}: source archive and CSVs contain different batteries")
        # Some platforms sort filenames differently. Restore the archived source order before subsampling.
        unit.cells[:] = [current[cell] for cell in source_order]
        for cell in unit.cells:
            cell.is_test = cell.cell_id in test
            if len(cell.y) != archived.iloc[0].rows_kept[cell.cell_id]:
                raise ValueError(f"{name}/{cell.cell_id}: different retained rows")
        truth = np.concatenate([c.y for c in unit.test_cells])
        cells = np.concatenate([np.repeat(c.cell_id, len(c.y)) for c in unit.test_cells])
        for row in archived.itertuples(index=False):
            estimate = []
            original = api.models[row.model]

            def capture(*args):
                prediction = original(*args)
                estimate.append(prediction)
                return prediction

            with patch.dict(api.models, {row.model: capture}):
                actual = api.evaluate(unit, row.view, row.model, row.seed, "source", api.context_cap)
            prediction, = estimate
            metrics, _ = summarize(cells, truth, prediction)
            np.testing.assert_allclose(metrics["macro_rmse_pp"], 100 * actual["rmse_cell_macro"], rtol=1e-10)
            if set(actual["per_cell"]) != set(row.per_cell) or actual["n_train_rows"] != row.n_train_rows:
                raise ValueError(f"{name}: changed official split or context")
            summary.append(dict(unit=name, model=row.model, view=row.view, seed=row.seed, **metrics,
                                paper_rmse_pp=100 * row.rmse_cell_macro))
        print(name, "complete", flush=True)
    rows = pd.DataFrame(summary)
    if len(rows) != 275 or rows.duplicated(["unit", "model", "view", "seed"]).any():
        raise ValueError("Expected 275 distinct published CPU evaluations")
    rows.to_csv(output / "peng_ml_by_seed.csv", index=False)
    medians = rows.groupby(["unit", "model", "view"])[["macro_rmse_pp", "macro_mape_pct", "paper_rmse_pp"]].median()
    medians["rmse_difference_pp"] = medians.macro_rmse_pp - medians.paper_rmse_pp
    medians.to_csv(output / "peng_ml.csv")


def compare_paper_winners(output, views, tuned, tabm):
    """Keep the model/view selected in the paper fixed when calculating the local MAPE."""
    ml = pd.read_csv(output / "peng_ml_by_seed.csv")
    ml["name"] = ml.model.map({"gbdt": "GBDT", "ridge": "Ridge"}) + " " + ml.view
    net = pd.read_csv(views)
    net = net[net.model.isin(["raw", "srl", "history"])].copy()
    net["name"] = "TabPFN " + net.model
    scores = pd.concat([ml, net], ignore_index=True)
    if len(scores) != 440 or scores.duplicated(["unit", "name", "seed"]).any():
        raise ValueError("Missing or duplicate Peng model/view/seed")
    source = pd.read_csv(tuned)
    extended = pd.read_csv(tabm).query("model == 'new_cell_bagged'").set_index("unit", verify_integrity=True)
    if set(source.unit) != set(extended.index):
        raise ValueError("TabM and original refits cover different groups")
    rows = []
    for group in source.itertuples(index=False):
        selected = scores[scores.unit.eq(group.unit) & scores.name.eq(group.peng_best_model)]
        if set(selected.seed) != set(range(5)) or not selected.scored_rows.eq(group.cycles).all():
            raise ValueError(f"{group.unit}: paper-selected model and current test differ")
        rmse, mape = selected[["macro_rmse_pp", "macro_mape_pct"]].median()
        stack = extended.loc[group.unit]
        rows.append(dict(unit=group.unit, paper_model=group.peng_best_model, paper_rmse_pp=group.peng_rmse_pp,
                         refit_rmse_pp=rmse, refit_mape_pct=mape, blend_rmse_pp=group.blend_rmse_pp,
                         blend_mape_pct=group.blend_mape_pct, rmse_gain_pct=100*(1-group.blend_rmse_pp/rmse),
                         mape_gain_pct=100*(1-group.blend_mape_pct/mape), tabm_stack_rmse_pp=stack.macro_rmse_pp,
                         tabm_stack_mape_pct=stack.macro_mape_pct, tabm_stack_rmse_gain_pct=100*(1-stack.macro_rmse_pp/rmse),
                         tabm_stack_mape_gain_pct=100*(1-stack.macro_mape_pct/mape), test_cycles=group.cycles))
    pd.DataFrame(rows).to_csv(output / "peng_article_refit.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--views", type=Path, help="Use saved refit metrics for the three TabPFN views")
    parser.add_argument("--tuned", type=Path, help="Use the winner named in the published comparison")
    parser.add_argument("--tabm", type=Path, help="Summary of the expanded TabM model pool")
    args = parser.parse_args()
    if args.views and args.tuned and args.tabm:
        compare_paper_winners(args.output, args.views, args.tuned, args.tabm)
    elif args.author and args.data and not (args.views or args.tuned or args.tabm):
        with threadpool_limits(limits=1):
            run(args.author, args.data, args.output)
    else:
        parser.error("Provide --author and --data to train, or --views, --tuned and --tabm to compare")
