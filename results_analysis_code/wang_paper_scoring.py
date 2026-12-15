"""Replay Nature Table 2 on Wang's test order and keep the exact-cell control."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from benchmarks.wang_archive import paths_from_log, scores as by_cell
from soh.constants import AUTHOR_REFIT_COMMITS, PROCESSED_RESULTS, REPLAY_TARGET_KEY
from soh.cycle_data import verify_commit
from soh.liu.pikan_table71 import author_metric_audit


def build(artifacts, source, refit):
    verify_commit(source, AUTHOR_REFIT_COMMITS["wang"])
    folder = PROCESSED_RESULTS / "selections"
    published = pd.read_csv(folder / "published_article_metrics.csv")
    published = published.loc[published.protocol.eq("Wang PINN · offline")].set_index("group")
    selected = pd.read_csv(folder / "offline_single.csv")
    selected = selected.loc[selected.protocol.eq("Wang PINN · offline")].set_index("group")
    reference = pd.read_csv(refit / "liu_test_predictions.csv", dtype={"target": np.float32})
    folds = json.loads((PROCESSED_RESULTS / "full_history/folds.json").read_bytes())
    controls = pd.read_csv(PROCESSED_RESULTS / "author_refit/wang_archive.csv").set_index("group")
    rows = []
    for group, single in selected.iterrows():
        dataset, _, batch = group.partition("_B")
        root = artifacts / "pikan_table71" / single.source
        raw = pd.read_csv(root / "test_rows_without_labels.csv")
        with np.load(root / "base_predictions_without_labels.npz", allow_pickle=False) as bank:
            column = bank["candidate_names"].tolist().index(single.model)
            raw["single"] = bank["base"][:, column]
        ref = reference.loc[reference.label.eq(group)].merge(
            raw[REPLAY_TARGET_KEY + ["single"]], on=REPLAY_TARGET_KEY, how="left", validate="one_to_one"
        )
        if not np.isfinite(ref[["single", "target", "recharge"]]).all().all():
            raise ValueError(f"{group}: missing or non-finite matched forecast")
        paper = published.loc[group]
        archive, = (source / "results/Ours").glob(f"{dataset}*.zip")
        prefix = f"{dataset} results/" + (f"{int(batch)-1}-{int(batch)-1}/" if batch else "")
        cells = {key: block.sort_values("cycle") for key, block in ref.groupby("cell")}
        errors, control = [], []
        with ZipFile(archive) as z:
            for run in range(1, 11):
                path = f"{prefix}Experiment{run}/"
                train, test = paths_from_log(z.read(path + "logging.txt"))
                if (set(train) != set(folds[group]["validation_folds"]) or set(test) != set(cells)
                        or len(set(test)) != len(test)):
                    raise ValueError(f"{group}, run {run}: cell split differs")
                ordered = pd.concat([cells[c] for c in test])
                truth, author = [np.load(BytesIO(z.read(path + f"{name}_label.npy")),
                                         allow_pickle=False).ravel() for name in ("true", "pred")]
                np.testing.assert_array_equal(truth, ordered.target)
                ordered_predictions = [author, ordered.recharge.to_numpy(), ordered.single.to_numpy()]
                run_errors = [author_metric_audit(dataset, truth, p) for p in ordered_predictions]
                errors.append([[r["author_rmse"], r["author_mape"]] for r in run_errors])
                control.append([by_cell(ordered.cell.to_numpy(), truth, p) for p in ordered_predictions])
                segments, excluded = run_errors[0]["author_segments"], run_errors[0]["author_excluded_rows"]
        (ar, am), (er, em), (sr, sm) = np.mean(errors, axis=0)
        (car, cam), (cer, cem), (csr, csm) = np.mean(control, axis=0)
        old = controls.loc[group]
        np.testing.assert_allclose([car, cam, cer, cem, csr, csm],
                                   [old.wang_rmse_pp, old.wang_mape_pct, old.recharge_rmse_pp,
                                    old.recharge_mape_pct, single.rmse_pp, single.mape_pct], atol=2e-6, rtol=0)
        matched = round(ar, 2) == paper.paper_rmse_pp and round(am, 2) == paper.paper_mape_pct
        rows.append(dict(group=group, our_rmse=er, our_mape=em, single_rmse=sr, single_mape=sm,
                         single_model=single.model, matched=matched, paper_rmse=paper.paper_rmse_pp,
                         paper_mape=paper.paper_mape_pct, archive_rmse=ar, archive_mape=am,
                         cells=len(cells), runs=len(errors), rows=len(ref), author_segments=segments,
                         author_scored_rows=len(ref)-excluded, id_our_rmse=cer, id_our_mape=cem,
                         id_single_rmse=csr, id_single_mape=csm, id_archive_rmse=car, id_archive_mape=cam))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--artifacts", type=Path, required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--refit", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "selections/wang_paper_scoring.csv")
    args = cli.parse_args()
    build(args.artifacts, args.source, args.refit).to_csv(args.output, index=False)
