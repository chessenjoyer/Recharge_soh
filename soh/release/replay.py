"""Replay the published Liu and Yohannes comparisons from pinned local artifacts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import soh.liu.pikan_full_history as history
import soh.liu.pikan_table71 as liu
import soh.yohannes.xjtu_ncm_regimes as ncm
import soh.yohannes.xjtu_physics_matched as neural
import soh.yohannes.xjtu_piekan_article_audit as yohannes_audit
import soh.yohannes.xjtu_piekan_matched_benchmark as yohannes
from soh.liu.pikan_author_honest_blends import offline_charge, predict_extra, smooth
from soh.liu.pikan_causal_blend_search import scoreable
from soh.liu.pikan_full_history_profiles import fit as fit_profiles
from soh.liu.pikan_wide_blends import predict_added
from soh.constants import (
    BENCHMARK_PROTOCOLS,
    BENCHMARK_THREADS,
    LIU_CHECKOUT,
    LIU_SNAPSHOT,
    PROCESSED_RESULTS as PROCESSED,
    PROJECT_ROOT as ROOT,
    REPLAY_LIU_BANKS as LIU_BANKS,
    REPLAY_METRICS as METRICS,
    REPLAY_REFIT_GROUPS as REFIT_GROUPS,
    REPLAY_TARGET_KEY as TARGET_KEY,
    REPLAY_YOHANNES_COMMIT as YOHANNES_COMMIT,
    YOHANNES_CHECKOUT,
)
from soh.release.evaluation import metrics_on_liu, sha256, verify_commit
from soh.release.summary import read_replay_recipes


def prediction_bank(folder, recipe):
    scores = pd.read_csv(folder / "all_subset_metrics.csv").set_index("recipe", verify_integrity=True)
    archive_row = scores.loc[recipe]
    selection = folder / "selection.json"
    if sha256(selection) != archive_row.locked_sha256:
        raise ValueError(f"Frozen recipe hash differs in {folder}")
    lock = json.loads(selection.read_bytes())
    frozen = next(row for row in lock["subsets"] if row["recipe"] == recipe)
    weights = frozen["weights_pct"]
    if weights != json.loads(archive_row.weights_pct) or sum(weights.values()) != 100:
        raise ValueError(f"Frozen weights differ in {folder}")
    rows = pd.read_csv(folder / "test_rows_without_labels.csv")
    if not rows.columns.isin([*TARGET_KEY, "observable"]).all() or rows.duplicated(TARGET_KEY).any():
        raise ValueError(f"Unexpected test manifest in {folder}")
    path = folder / "base_predictions_without_labels.npz"
    with np.load(path, allow_pickle=False) as artifact:
        if "final_predictions" in artifact.files:
            names = artifact["recipe_names"].tolist()
            forecast = artifact["final_predictions"][:, names.index(recipe)]
        else:
            weights_vector = [weights.get(name, 0) / 100 for name in artifact["candidate_names"]]
            forecast = artifact["base"] @ weights_vector
    if len(forecast) != len(rows) or not np.isfinite(forecast).all():
        raise ValueError(f"Invalid forecasts in {folder}")
    return rows.assign(prediction=forecast), lock, weights, archive_row


def refit_liu(label, lock, weights, repo):
    cohort = liu.COHORTS[history.NAMES.index(label)]
    dataset, batch, group, nominal = cohort
    development_paths, test_paths = liu.cell_files(dataset, batch, group, repo=repo)
    frame, x = history.read_profiles(development_paths, nominal, repo=repo)
    held, z = history.read_profiles(test_paths, repo=repo)
    if not set(frame.cell).isdisjoint(held.cell) or "target" in held:
        raise ValueError(f"Target or battery overlap in {label}")
    ids = np.flatnonzero(scoreable(frame))
    if label == "MIT":
        bank = {name: predict_added(name, frame, x["CatBoost_history"], ids, z["CatBoost_history"])
                for name in weights}
    elif label == "XJTU_B3":
        bank = {name: predict_extra(name, x["sensor_history"][ids], frame.target.to_numpy()[ids],
                                    z["sensor_history"], offline_charge(x["CatBoost_raw"])[ids],
                                    offline_charge(z["CatBoost_raw"])) for name in weights}
    else:
        bank = fit_profiles((frame, x), (held, z))
    estimate = sum(weight / 100 * smooth(held, bank[name], lock["filters"][name])
                   for name, weight in weights.items())
    return held.assign(prediction=estimate)


def run_liu(artifacts, compact_dir, output, refit):
    repo = artifacts / LIU_CHECKOUT
    verify_commit(repo, liu.COMMIT)
    author_out = output / "liu_author"
    liu.run(author_source=artifacts / LIU_SNAPSHOT, repo=repo, output=author_out, artifacts=artifacts)
    rows = pd.read_csv(author_out / "test_predictions.csv")
    if rows.duplicated(TARGET_KEY).any():
        raise ValueError("Duplicate Liu test battery and cycle")
    author = pd.read_csv(author_out / "metrics.csv").query("method == 'published_checkpoint'")
    source_cells = pd.read_csv(author_out / "cells.csv")
    workbook = pd.read_csv(author_out / "published_workbook_check.csv")
    table71 = pd.read_csv(author_out / "published_table71.csv")
    folds = json.loads((PROCESSED / "full_history/folds.json").read_bytes())
    records, predictions = [], []
    for index, published in enumerate(read_replay_recipes()):
        label = published["label"]
        dataset, batch, group, _ = liu.COHORTS[index]
        part = rows.loc[rows.dataset.eq(dataset) & rows.group.eq(group)].copy()
        test_cells = set(part.cell)
        split = folds[label]
        development = set(split["validation_folds"])
        upstream_development = source_cells.loc[
            source_cells.dataset.eq(dataset) & source_cells.group.eq(group) & source_cells.split.eq("train"), "source"
        ].str.removeprefix("Data/")
        if test_cells != set(split["test_cells"]) or not test_cells.isdisjoint(development):
            raise ValueError(f"Liu battery split differs in {label}")
        if set(upstream_development) != development:
            raise ValueError(f"Liu development batteries differ in {label}")
        if (len(test_cells), len(part)) != (published["test_cells"], published["matched_rows"]):
            raise ValueError(f"Unexpected test coverage in {label}")
        if published["run"] == "compact_five":
            folder = compact_dir / label
        else:
            folder = artifacts / "pikan_table71" / LIU_BANKS[label]
            if not folder.is_dir() and published["run"] == "full_history_compact":
                folder = artifacts / "pikan_table71/full_history_compact" / label
        past, lock, weights, archive = prediction_bank(folder, published["recipe"])
        recorded = lock["folds"] if "folds" in lock else lock["development_cells"]
        if set(recorded) != development or set(past.cell) != test_cells:
            raise ValueError(f"Archived split differs in {label}")
        old_prediction, scores, omitted = metrics_on_liu(part, past)
        np.testing.assert_allclose(scores, [published[m] for m in METRICS], atol=1e-9, rtol=0)
        baseline = author.loc[author.dataset.eq(dataset) & author.group.eq(group)].iloc[0]
        mode = "frozen_predictions"
        evaluated = old_prediction
        if refit and label in REFIT_GROUPS:
            evaluated, fitted_scores, _ = metrics_on_liu(part, refit_liu(label, lock, weights, repo))
            np.testing.assert_allclose(fitted_scores, scores, atol=1e-6, rtol=0)
            np.testing.assert_allclose(evaluated, old_prediction, atol=1e-6, rtol=0)
            mode = "fixed_recipe_refit"
            scores = fitted_scores
        article = table71.loc[table71.dataset.eq(dataset) & table71.group.eq(group)]
        exact = workbook.loc[workbook.dataset.eq(dataset) & workbook.group.eq(group)]
        record = dict(label=label, test_batteries=len(test_cells), matched_cycles=len(part), scored_cycles=len(part)-omitted,
                      recipe=published["recipe"], model_count=published["model_count"], replay_mode=mode,
                      selection_sha256=archive.locked_sha256)
        for metric, score in zip(METRICS, scores, strict=True):
            table_min = article.loc[article.metric.eq(metric.upper()), "converted_value"].min()
            exact_min = 100 * exact.loc[exact.metric.eq(metric.upper()), "workbook_mean"].min()
            np.testing.assert_allclose(table_min, published[f"paper_{metric}"], atol=1e-12, rtol=0)
            record.update({f"paper_{metric}": table_min, f"workbook_{metric}": exact_min,
                           f"checkpoint_{metric}": baseline[f"author_{metric}"], f"recharge_{metric}": score,
                           f"improvement_{metric}_pct": 100 * (1 - score / table_min)})
        records.append(record)
        predictions.append(part.assign(label=label, recharge=evaluated))
        print(f"{label}: {mode}, RMSE {scores[0]:.6f}, MAPE {scores[1]:.6f}", flush=True)
    pd.DataFrame(records).to_csv(output / "liu.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "liu_test_predictions.csv", index=False)


def refit_yohannes(short_root, output, compact_path, author):
    protocol = json.loads((short_root / "protocol.json").read_bytes())
    frozen = json.loads(compact_path.read_bytes())
    members = set(frozen["recipes"]["profile_blend"]["weights"]) | set(frozen["recipes"]["smooth_record"]["weights"])
    seeds = sorted(int(name.removeprefix("Transformer seed ")) for name in members if name.startswith("Transformer seed "))
    config = neural.Config(**protocol["configs"]["Transformer"])
    device = torch.device(protocol["device"])
    data, _, _, _, meta = yohannes.inputs(author=author)
    splits = neural.tensors(data, device, config.window)
    rows = []
    output.mkdir()
    for seed in seeds:
        path = short_root / "checkpoints" / f"Transformer_{seed}.pth"
        if sha256(path) != frozen["checkpoint_sha256"][f"Transformer seed {seed}"]:
            raise ValueError(f"ReCharge Transformer checkpoint changed for seed {seed}")
        original = neural.CausalTransformer(config.window).to(device)
        original.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        previous = neural.infer(original, splits["test"][0]).cpu().numpy().ravel()
        fitted, state, stats = neural.train(config, seed, splits, {}, device)
        values = neural.infer(fitted, splits["test"][0]).cpu().numpy().ravel()
        new_path = output / path.name
        torch.save(state, new_path)
        observed = yohannes.metric(meta["test"].assign(prediction=values))
        archived = yohannes.metric(meta["test"].assign(prediction=previous))
        delta = float(np.max(np.abs(previous - values)))
        rows.append(dict(seed=seed, best_epoch=stats["best_epoch"], max_prediction_delta=delta,
                         archive_rmse=archived["rmse"], archive_mape=archived["mape"],
                         refit_rmse=observed["rmse"], refit_mape=observed["mape"]))
        print(f"Yohannes Transformer seed {seed}, epoch {stats['best_epoch']}, max difference {delta:.2e}",
              flush=True)
    pd.DataFrame(rows).to_csv(output / "refit.csv", index=False)


def run_yohannes(artifacts, output, refit):
    author = artifacts / YOHANNES_CHECKOUT
    verify_commit(author, YOHANNES_COMMIT)
    yohannes_audit.run(author=author, output=output / "yohannes_author")
    ncm_path = output / "yohannes_recharge"
    reference = PROCESSED / "pi_ekan"
    short_root = artifacts / "xjtu_physics_matched"
    compact_path = reference / "ncm_compact_selection.json"
    ncm.run(short_root, artifacts / "xjtu_ncm_full_history", compact_path, ncm_path, author=author)
    for new, previous, keys in (("comparison.csv", "ncm_regime_comparison.csv", ["model", "regime"]),
                                ("per_cell.csv", "ncm_regime_per_cell.csv", ["model", "cell"])):
        observed = pd.read_csv(ncm_path / new).set_index(keys, verify_integrity=True).sort_index()
        saved = pd.read_csv(reference / previous).set_index(keys, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(observed.index, saved.index)
        np.testing.assert_allclose(observed[[*METRICS, "test_rows"]], saved[[*METRICS, "test_rows"]],
                                   atol=1e-6, rtol=0)
    if refit:
        refit_yohannes(short_root, output / "yohannes_neural_refit", compact_path, author)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT, help="Directory containing the upstream and working artifacts/")
    parser.add_argument("--liu-compact-dir", type=Path,
                        help="Override the compact Liu forecast bank (default: workspace/artifacts/pikan_table71/compact_five)")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the completed replay")
    parser.add_argument("--benchmark", choices=BENCHMARK_PROTOCOLS, default="both")
    parser.add_argument("--refit-liu", action="store_true", help="Refit the five released classical-model recipes")
    parser.add_argument("--refit-yohannes", action="store_true", help="Retrain the three selected NCM Transformers")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    artifacts = args.workspace.resolve() / "artifacts"
    compact_dir = args.liu_compact_dir or artifacts / "pikan_table71/compact_five"
    torch.set_num_threads(BENCHMARK_THREADS)
    with threadpool_limits(limits=BENCHMARK_THREADS):
        if args.benchmark in ("both", "liu"):
            run_liu(artifacts, compact_dir.resolve(), output, args.refit_liu)
        if args.benchmark in ("both", "yohannes"):
            run_yohannes(artifacts, output, args.refit_yohannes)


if __name__ == "__main__":
    main()
