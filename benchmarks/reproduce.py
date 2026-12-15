"""Rebuild the SoH tables from saved predictions and check them against the published results."""

import argparse
import json
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

from benchmarks import peng_online_selection, wang_archive
from benchmarks.update_blend_readme import overall_scores, report_protocols
from experiments.xjtu_capacity import evaluate, heldout
from results_analysis_code import published_table
from soh.constants import PROCESSED_RESULTS, PROJECT_ROOT
from soh.release import check_release


def verify_outputs(actual, published, filenames):
    for name in filenames:
        result = actual / name
        reference = published / name
        if name.endswith(".json"):
            if json.loads(result.read_bytes()) != json.loads(reference.read_bytes()):
                raise ValueError(f"{name}: reproduced validation plan differs from the release")
            continue
        pd.testing.assert_frame_equal(
            pd.read_csv(result), pd.read_csv(reference),
            check_exact=False, rtol=0, atol=1e-8, obj=name,
        )


def replay_peng(output):
    output.mkdir()
    peng_online_selection.select(PROCESSED_RESULTS, output)
    peng_online_selection.score(PROCESSED_RESULTS, output)
    verify_outputs(output, PROCESSED_RESULTS / "peng_online_selection",
                   ["plans.json", "validation_candidates.csv", "validation_summary.csv", "test_cells.csv",
                    "test_by_seed.csv", "paired_intervals.csv", "comparison.csv"])


def replay_xjtu(output, refit_artifacts=None):
    output.mkdir()
    evaluate.evaluate(output, inputs=heldout.RESULTS)
    verify_outputs(output, heldout.RESULTS, ["selection.json", "comparison.csv", "by_group.csv",
                                            "selected_by_group.csv", "selected_by_cell.csv"])
    components = heldout.RESULTS / "selected_components_test.csv.gz"
    if refit_artifacts is not None:
        from experiments.xjtu_capacity.refit_selected import refit

        refit(refit_artifacts.resolve(), output)
        components = output / components.name
        verify_outputs(output, heldout.RESULTS, [components.name])
    heldout.score(components, output)
    verify_outputs(output, heldout.RESULTS, ["heldout_comparison.csv", "heldout_by_seed.csv",
                                            "heldout_by_cell.csv", "heldout_predictions.csv.gz"])


def archive_averages(output):
    """Average Wang and Yohannes scores over runs and Zhao scores over cells."""
    metrics = ["rmse_pp", "mape_pct"]
    wang = PROCESSED_RESULTS / "author_refit"
    wang_runs = pd.read_csv(wang / "wang_archive_runs.csv")
    if any(set(g.experiment) != set(range(1, 11)) or len(g) != 10 for _, g in wang_runs.groupby("group")):
        raise ValueError("Missing or repeated Wang experiment")
    wang_archive.summarize_runs(wang_runs).to_csv(output / "wang_archive.csv")
    verify_outputs(output, wang, ["wang_archive.csv"])

    yohannes = PROCESSED_RESULTS / "yohannes_chemistries"
    data = pd.read_csv(yohannes / "archive.csv")
    runs = data[data.run.str.isdigit()].set_index(["dataset", "run"], verify_integrity=True).sort_index()
    published = pd.read_csv(yohannes / "matched_offline.csv").set_index("dataset", verify_integrity=True)
    expected = pd.MultiIndex.from_product([published.index, list(map(str, range(1, 11)))], names=runs.index.names)
    pd.testing.assert_index_equal(runs.index, expected.sort_values())
    mean = runs.groupby("dataset")[metrics].mean().add_prefix("mean10_metrics_")
    pd.testing.assert_frame_equal(mean, published.loc[mean.index, mean.columns], rtol=0, atol=1e-8)
    mean.to_csv(output / "yohannes_archive.csv")

    zhao = PROCESSED_RESULTS / "pgkan_age_residual"
    cells = pd.read_csv(zhao / "test_cells.csv").set_index(["group", "method", "cell"], verify_integrity=True)
    published = pd.read_csv(zhao / "comparison.csv").set_index("group", verify_integrity=True)
    expected_cells = cells.xs("current", level="method").rows.sort_index()
    for method in ("candidate", "selected"):
        pd.testing.assert_series_equal(expected_cells, cells.xs(method, level="method").rows.sort_index())
    grouped = cells.groupby(["group", "method"])[metrics].mean().unstack("method")
    grouped.columns = [f"test_{method}_{metric}" for metric, method in grouped.columns]
    pd.testing.assert_frame_equal(grouped, published.loc[:, grouped.columns].sort_index(), rtol=0, atol=1e-8)
    grouped.to_csv(output / "zhao_test.csv")


def write_article_tables(output):
    """Export the README comparisons to CSV, recomputing Peng and Zhao scores from cell errors."""
    recalculated = {
        "Peng · online": pd.read_csv(output / "peng/comparison.csv"),
        "Zhao PGKAN · online": pd.read_csv(output / "zhao_test.csv"),
    }
    tables, summaries = [], []
    for protocol, (frame, recipes) in report_protocols().items():
        if protocol in recalculated:
            scores = recalculated[protocol].set_index("group", verify_integrity=True).loc[frame.group]
            columns = {"our_rmse": "test_selected_rmse_pp", "our_mape": "test_selected_mape_pct"}
            if protocol == "Peng · online":
                columns.update(our_val_rmse="val_selected_rmse_pp", our_val_mape="val_selected_mape_pct")
            for dest, source in columns.items():
                fresh = scores[source].set_axis(frame.index)
                pd.testing.assert_series_equal(frame[dest], fresh, check_names=False, rtol=0, atol=2e-6)
                frame[dest] = fresh
        summary = published_table.summary(frame, overall_scores(frame))
        summary["protocol"], summary["groups"] = protocol, len(frame)
        summary["validation_rows"] = frame.validation_rows.sum()
        summaries.append(summary)
        origin = "recomputed_from_cell_scores" if protocol in recalculated else "released_protocol_metrics"
        ensemble = frame.group.map(recipes).str.replace("`", "", regex=False).str.replace("<br>", " | ", regex=False)
        frame = frame.assign(protocol=protocol, ensemble=ensemble, ensemble_test_source=origin)
        if frame.ensemble.isna().any():
            raise ValueError(f"{protocol}: missing ensemble recipe")
        tables.append(frame)
    table = pd.concat(tables, ignore_index=True)
    metrics = ["validation_rows", "paper_val_rmse_pp", "paper_val_mape_pct", "paper_rmse_pp", "paper_mape_pct",
               "comparable_rmse", "comparable_mape", "single_val_rmse", "single_val_mape", "single_rmse", "single_mape",
               "our_val_rmse", "our_val_mape", "our_rmse", "our_mape", "author_val_rmse", "author_val_mape",
               "author_rmse", "author_mape"]
    columns = ["protocol", "group", "single_model", "ensemble", "paper_model", "author_model",
               *metrics, "ensemble_test_source", "scope", "source"]
    table[columns].set_index(["protocol", "group"], verify_integrity=True).to_csv(output / "article_metrics.csv")
    pd.DataFrame(summaries)[["protocol", "groups", *metrics]].to_csv(output / "article_summary.csv", index=False)
    return len(tables), len(table)


def reproduce(output, refit_xjtu=None):
    output = output.resolve()
    if output.exists():
        if not output.is_dir():
            raise ValueError(f"Expected an output directory: {output}")
        if any(output.iterdir()) and not (output / "article_metrics.csv").is_file():
            raise ValueError(f"Choose an empty directory or a previous reproduction: {output}")
    if refit_xjtu is None and (output / "xjtu/selected_components_test.csv.gz").exists():
        raise ValueError("This output contains refitted XJTU components. Use --refit-xjtu or a separate --output.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        replay_peng(stage / "peng")
        replay_xjtu(stage / "xjtu", refit_xjtu)
        archive_averages(stage)
        protocols, groups = write_article_tables(stage)
        check_release.main()
        subprocess.run([sys.executable, "-m", "benchmarks.update_blend_readme", "--check"], cwd=PROJECT_ROOT, check=True)
        copytree(stage, output, dirs_exist_ok=True)
    print(f"Verified {groups} article rows in {protocols} protocols. Results: {output}")
    if refit_xjtu is not None:
        print(f"Refitted MLP, CatBoost and RBF on five seeds: {output / 'xjtu/selected_components_test.csv.gz'}")
    print("Peng: validation selection and test from cell scores. Pooled XJTU: validation and test from cycle predictions.")
    print("Zhao: test from cell scores. Wang and Yohannes: archive run averages. Other article entries use saved metrics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Output directory (default: runs/reproduced or runs/reproduced_xjtu_refit)")
    parser.add_argument("--refit-xjtu", type=Path, metavar="ARTIFACTS",
                        help="Train MLP, CatBoost and RBF on pooled XJTU before scoring the ensemble")
    args = parser.parse_args()
    default = "reproduced_xjtu_refit" if args.refit_xjtu else "reproduced"
    reproduce(args.output or Path("runs") / default, args.refit_xjtu)
