"""Identify the HNEI input window from archived targets and predictions, then refit on it."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.constants import ARTIFACTS, PROCESSED_RESULTS, REPLAY_YOHANNES_COMMIT, YOHANNES_CHECKOUT
from soh.cycle_data import verify_commit
from soh.yohannes.all_chemistries import one_dataset
from soh.yohannes.chemistry_data import FOLDERS, PUBLISHED_WINDOW
from soh.yohannes.chemistry_models import scores
from soh.yohannes.refit_blend import mix, prepare
from soh.yohannes.refit_chemistry_checkpoints import fit


GROUP = "NCM_LCO"


def publish_matched(work, out):
    primary = pd.read_csv(out / "summary.csv")
    blends = pd.read_csv(out / "refit_blend.csv")
    archive = pd.read_csv(out / "archive.csv")
    checkpoints = pd.read_csv(out / "checkpoints.csv")
    corrected = pd.read_csv(out / "hnei_matched.csv")
    corrected_base = pd.read_csv(work / "tables" / f"{GROUP}_models.csv")
    check = pd.read_csv(out / "hnei_window_audit.csv").query("replay_matches").iloc[0]
    results = []
    for group in FOLDERS:
        if group == GROUP:
            row = corrected.query("mode == 'offline'").iloc[0]
            window, diff = row.window, check.max_abs_forecast_diff
            if row.shared_rows != row.rows or row.rows != check.rows:
                raise ValueError("The HNEI archive and corrected test keys do not coincide")
            base = corrected_base.query("mode == 'offline' and family == 'blend'").iloc[0].config
            ensemble_rmse = row.shared_author_ensemble_rmse_pp
            ensemble_mape = row.shared_author_ensemble_mape_pct
        else:
            row = blends[(blends.dataset == group) & (blends["mode"] == "offline")].iloc[0]
            default = primary[(primary.dataset == group) & (primary["mode"] == "offline")].iloc[0]
            audit = checkpoints[checkpoints.dataset == group]
            ensemble = audit[audit.run == "uniform_10_predictions"].iloc[0]
            if (not audit.labels_identical.all() or not (audit.rows == row.rows).all()
                    or not default.archive_labels_match_offline or audit.max_abs_prediction_diff.count() != 10):
                raise ValueError(f"{group}: archived target vector or checkpoints are unavailable")
            base, window = default.composition, PUBLISHED_WINDOW
            diff = audit.max_abs_prediction_diff.max()
            ensemble_rmse, ensemble_mape = ensemble.rmse_pp, ensemble.mape_pct
        paper = archive[(archive.dataset == group) & (archive.run == "mean_10_metrics")].iloc[0]
        if row.rows != paper.rows or diff >= 3e-6:
            raise ValueError(f"{group}: predictions do not reproduce the original archive")
        descriptions = {k: v["config"] for k, v in json.loads(base).items()}
        descriptions["IAW-PI-EKAN"] = "upstream PIEKANTrainer, seed 43"
        composition = {k: dict(weight=w, config=descriptions[k]) for k, w in json.loads(row.weights).items()}
        result = dict(dataset=group, window=window, rows=int(row.rows), exact_test_labels=True,
                      max_abs_checkpoint_diff=diff, rmse_pp=row.rmse_pp, mape_pct=row.mape_pct,
                      mean10_metrics_rmse_pp=paper.rmse_pp, mean10_metrics_mape_pct=paper.mape_pct,
                      mean10_forecasts_rmse_pp=ensemble_rmse, mean10_forecasts_mape_pct=ensemble_mape)
        for metric, unit in (("rmse", "pp"), ("mape", "pct")):
            for ref in ("mean10_metrics", "mean10_forecasts"):
                result[f"{metric}_gain_vs_{ref}_pct"] = 100 * (1 - result[f"{metric}_{unit}"] / result[f"{ref}_{metric}_{unit}"])
        result["composition"] = json.dumps(composition, sort_keys=True)
        results.append(result)
    pd.DataFrame(results).to_csv(out / "matched_offline.csv", index=False)


def identify(author, loader, net):
    results = author / "Results/SOH_estimation/IAW_PI_EKAN_SOH" / GROUP
    csvs = author / "DataSet" / FOLDERS[GROUP]
    safe = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType]
    checks, matches = [], []
    for directory in sorted(p for p in csvs.iterdir() if p.is_dir()):
        cfg = loader.get_dataset_config(GROUP, dataset_dir=directory)
        with redirect_stdout(StringIO()):
            data = loader.load_dataset(SimpleNamespace(batch_size=256, normalization_method="min-max"), cfg)
        x, _, yt, _ = data["test"].dataset.tensors
        y = yt.numpy().ravel()
        diffs, forecasts = [], []
        for idx in range(1, 11):
            exp = results / f"Experiment_{idx}"
            labels = np.load(exp / "true_label.npy", allow_pickle=False).ravel()
            if not np.array_equal(y, labels):
                continue
            archive = np.load(exp / "pred_label.npy", allow_pickle=False).ravel()
            with torch.serialization.safe_globals(safe), torch.inference_mode():
                ckpt = torch.load(exp / "model.pth", weights_only=True, map_location="cpu")
                net.load_state_dict(ckpt["solution_u"])
                pred = net(x).numpy().ravel()
            diffs.append(float(np.max(np.abs(pred - archive))))
            forecasts.append(archive)
        match = len(diffs) == 10 and max(diffs) < 3e-6
        checks.append(dict(window=directory.name, rows=len(y), target_matching_runs=len(diffs),
                           max_abs_forecast_diff=max(diffs, default=np.nan), replay_matches=match))
        if match:
            frame = pd.DataFrame(dict(cell=data["sample_cells"]["test"], cycle=data["sample_cycle_indices"]["test"],
                                      target=y, archive_mean=np.mean(forecasts, axis=0, dtype=np.float64)))
            matches.append((directory.name, frame))
    if len(matches) != 1:
        raise ValueError(f"Expected one input representation to reproduce all checkpoints; found {len(matches)}")
    return pd.DataFrame(checks), *matches[0]


def run(author, work, out):
    sys.path.insert(0, str(author.resolve()))
    from dataloader import dataloader as loader
    from model.pi_ekan import PIEfficientKAN
    net = PIEfficientKAN([8, 20, 1]).eval()
    audit, window, reference = identify(author, loader, net)
    out.mkdir(parents=True, exist_ok=True)
    audit.to_csv(out / "hnei_window_audit.csv", index=False)
    tables, preds = work / "tables", work / "predictions"
    for d in (tables, preds):
        d.mkdir(parents=True, exist_ok=True)
    for third in (False, True):
        one_dataset(GROUP, author, loader, tables, preds, after_charge_only=third, window=window)
    refit = fit(GROUP, author, work / "author", "cpu", 43, window)
    net.load_state_dict(torch.load(work / "author" / GROUP / "solution_u.pth", weights_only=True, map_location="cpu"))
    rows = []
    archive_stats = pd.read_csv(tables / f"{GROUP}_reference.csv")
    archived = archive_stats.loc[archive_stats.run == "mean_10_metrics"].iloc[0]
    for mode in ("online", "after_charge", "offline"):
        prepare(GROUP, author, work, mode, loader, window)
        hybrid = mix(GROUP, mode, work, net)
        test = pd.read_csv(preds / f"{GROUP}_{mode}_hybrid.csv.gz")
        aligned = reference.merge(test, on=["cell", "cycle"], how="inner", validate="one_to_one")
        np.testing.assert_allclose(aligned.target_x, aligned.target_y, rtol=0, atol=1e-7)
        ref = scores(aligned.target_x, aligned.archive_mean)
        own = scores(aligned.target_x, aligned.hybrid)
        if mode == "offline" and (len(aligned) != len(reference) or len(aligned) != len(test)):
            raise ValueError("Offline does not exactly match the 1,202 published test cycles")
        rows.append(dict(window=window, **hybrid, shared_rows=len(aligned), shared_rmse_pp=own["rmse_pp"],
                         shared_mape_pct=own["mape_pct"], shared_author_ensemble_rmse_pp=ref["rmse_pp"],
                         shared_author_ensemble_mape_pct=ref["mape_pct"], archive_mean10_rmse_pp=archived.rmse_pp,
                         archive_mean10_mape_pct=archived.mape_pct, author_refit_best_epoch=refit["best_epoch"],
                         author_refit_epochs=refit["epochs"], author_refit_seed=refit["seed"]))
    pd.DataFrame(rows).to_csv(out / "hnei_matched.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, default=YOHANNES_CHECKOUT)
    parser.add_argument("--work", type=Path, default=ARTIFACTS / "yohannes_hnei_matched")
    parser.add_argument("--out", type=Path, default=PROCESSED_RESULTS / "yohannes_chemistries")
    parser.add_argument("--summarize-only", action="store_true", help="Rebuild the eight-row matched table from completed runs.")
    args = parser.parse_args()
    verify_commit(args.author, REPLAY_YOHANNES_COMMIT)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        if not args.summarize_only:
            run(args.author, args.work, args.out)
        publish_matched(args.work, args.out)
