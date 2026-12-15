"""Audit all PIKAN Table 7.1 cohorts and test a fixed causal SoH smoother."""
import hashlib
import importlib.util
import json
import re
import subprocess
from types import SimpleNamespace
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from recharge_baseline.pikan_catboost import author_module
from soh.xjtu.xjtu_b1_cellwise_upgrade import filtered
from soh.xjtu.xjtu_pikan_matched_upgrade import score
from soh.constants import (
    ARTIFACTS as ART,
    LIU_AUTHOR_JUMPS as AUTHOR_JUMPS,
    LIU_COHORTS as COHORTS,
    LIU_COMMIT as COMMIT,
    LIU_OUT as OUT,
    LIU_REPO as REPO,
    XJTU_PIKAN_MATCHED_UPGRADE_DATA as DATA,
)
from soh.cycle_data import cell_files


def read_profile(reader, path, nominal, *, repo=REPO):
    raw = pd.read_csv(path)
    raw.insert(raw.shape[1] - 1, "cycle index", np.arange(len(raw)))
    cycle = reader.delete_3_sigma(raw)["cycle index"].to_numpy()
    data = reader.read_one_csv(path, nominal).to_numpy(dtype=np.float32)
    if data.shape != (len(cycle), 18) or not np.isfinite(data).all():
        raise ValueError(f"Unexpected dimensions or non-finite data: {path}")
    cell = path.relative_to(repo / "Data").as_posix()
    frame = pd.DataFrame(dict(cell=cell, cycle=cycle[:-1], next_cycle=cycle[1:], target=data[:-1, -1]))
    return data, frame


def parse_table(*, repo=REPO):
    readme = (repo / "README.md").read_text(encoding="utf-8")
    section = readme.split("### 7.1.", 1)[1].split("### 7.2.", 1)[0]
    rows = []
    method = None
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        model, metric, *values = (item.strip() for item in line.strip("|").split("|"))
        if metric not in ("RMSE", "MAPE"):
            continue
        method = model or method
        for (dataset, batch, group, _), raw in zip(COHORTS, values, strict=True):
            value = float(raw)
            rows.append(dict(dataset=dataset, batch=(batch + 1 if batch is not None else None),
                             group=group, model=method, metric=metric, table_value=value,
                             converted_value=value * 100, unit="pp" if metric == "RMSE" else "percent"))
    if len(rows) != 11 * 8 * 2:
        raise ValueError(f"Unexpected Table 7.1 shape: {len(rows)}")
    return pd.DataFrame(rows)


def workbook_means(table, *, repo=REPO):
    rows = []
    for model, folder in (("PIKAN (ours)", "PIKAN_opt"), ("PIKAN (medium)", "PIKAN_medium")):
        for dataset in ("XJTU", "TJU", "MIT", "HUST"):
            path = repo / f"processed_results/results_soh-estimation/{folder}/{folder}_{dataset}_results_best.xlsx"
            with ZipFile(path) as archive:
                sheets = sorted(n for n in archive.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
                groups = [row for row in COHORTS if row[0] == dataset]
                for sheet, (_, batch, group, _) in zip(sheets, groups, strict=True):
                    root = ElementTree.fromstring(archive.read(sheet))
                    numeric = [[c.findtext("{*}v") for c in row.findall("{*}c")]
                               for row in root.findall(".//{*}row")[1:]]
                    values = np.array([[float(v) for v in row[:4]] for row in numeric])
                    np.testing.assert_array_equal(values[:, 0], np.arange(1, 11))
                    for col, metric in ((2, "MAPE"), (3, "RMSE")):
                        published = table.loc[table.dataset.eq(dataset) & table.group.eq(group)
                                              & table.model.eq(model) & table.metric.eq(metric), "table_value"].item()
                        computed = values[:, col].mean()
                        rows.append(dict(dataset=dataset, group=group, model=model, metric=metric,
                                         workbook_mean=computed, table_value=published,
                                         agrees_rounded=np.isclose(round(computed, 4), published, atol=1e-12, rtol=0)))
    return pd.DataFrame(rows)


def aggregate(meta, prediction):
    truth = meta.target.to_numpy()
    pooled = score(truth, prediction)
    parts = [score(truth[i], prediction[i]) for i in meta.groupby("cell", sort=False).indices.values()]
    return {**pooled, **{f"macro_{k}": float(np.mean([p[k] for p in parts])) for k in pooled},
            "macro_mape_prediction_denominator": float(np.mean([
                100 * np.mean(abs((prediction[i] - truth[i]) / prediction[i]))
                for i in meta.groupby("cell", sort=False).indices.values()
            ]))}


def author_metric_audit(dataset, truth, prediction):
    """Replicate the archived analysis scripts, including their boundary convention."""
    boundaries = np.r_[np.flatnonzero(np.diff(truth) > AUTHOR_JUMPS[dataset]), len(truth)]
    starts = np.r_[0, boundaries[:-1] + 1]
    if (boundaries <= starts).any():
        return dict(author_segments=len(boundaries), author_excluded_rows=len(boundaries) - 1,
                    author_rmse=None, author_mape=None)
    segments = [score(prediction[a:b], truth[a:b]) for a, b in zip(starts, boundaries, strict=True)]
    return dict(author_segments=len(segments), author_excluded_rows=len(segments) - 1,
                author_rmse=float(np.mean([p["rmse"] for p in segments])),
                author_mape=float(np.mean([p["mape"] for p in segments])))


def predict(model, x):
    with torch.inference_mode():
        return np.concatenate([model(part).ravel().cpu().numpy()
                               for part in torch.from_numpy(x).split(8192)])


def run(*, author_source=None, repo=REPO, output=OUT, artifacts=ART):
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise ValueError(f"Expected PIKAN commit {COMMIT}, found {actual}")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    source = author_module(author_source)
    spec = importlib.util.spec_from_file_location("pikan_published_data", repo / "dataloader/dataloader.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reader = module.DF(SimpleNamespace(normalization_method="min-max"))
    table = parse_table(repo=repo)
    table.to_csv(output / "published_table71.csv", index=False)
    workbook_means(table, repo=repo).to_csv(output / "published_workbook_check.csv", index=False)
    rows, all_cells, all_pred, tju_diagnostics = [], [], [], []
    for dataset, batch, group, nominal in COHORTS:
        train, test = cell_files(dataset, batch, group, repo=repo)
        stem = dataset if batch is None else f"{dataset}_{batch}"
        models = repo / f"pretrained_models/PIKAN/model_{stem}.pth"
        weights = torch.load(models, map_location="cpu", weights_only=True)
        model = source.Solution_u().eval()
        model.load_state_dict(weights["solution_u"])
        profiles = [(p, *read_profile(reader, p, nominal, repo=repo)) for p in test]
        x = np.concatenate([values[:-1, :-1] for _, values, _ in profiles])
        meta = pd.concat([frame for _, _, frame in profiles], ignore_index=True)
        if stem == "XJTU_0":
            previous_predictions = artifacts / "xjtu_b1_pikan_smoothing/predictions.csv"
            data = artifacts / DATA.relative_to(ART)
            if data.is_file():
                with np.load(data, allow_pickle=False) as tensors:
                    np.testing.assert_array_equal(x, tensors["test_x1"])
                    np.testing.assert_array_equal(meta.target.to_numpy(), tensors["test_y1"].ravel())
            if previous_predictions.is_file():
                previous = pd.read_csv(previous_predictions)
                np.testing.assert_array_equal(meta.cycle, previous.cycle)
        forecast = predict(model, x).astype(float)
        if dataset == "TJU":
            for index in range(3):
                if index == batch:
                    alternative = forecast
                else:
                    checkpoint = repo / f"pretrained_models/PIKAN/model_TJU_{index}.pth"
                    alternate_weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    model.load_state_dict(alternate_weights["solution_u"])
                    alternative = predict(model, x).astype(float)
                tju_diagnostics.append(dict(
                    group=group, checkpoint_index=index, designated=index == batch, **aggregate(meta, alternative),
                ))
        adjusted = filtered(meta, forecast, 3, 0)
        before, after = aggregate(meta, forecast), aggregate(meta, adjusted)
        truth = meta.target.to_numpy()
        before.update(author_metric_audit(dataset, truth, forecast))
        after.update(author_metric_audit(dataset, truth, adjusted))
        digest = hashlib.sha256(models.read_bytes()).hexdigest()
        common = dict(dataset=dataset, batch=(batch + 1 if batch is not None else None),
                      group=group, nominal_capacity_ah=nominal, train_cells=len(train), test_cells=len(test),
                      test_rows=len(meta), checkpoint_sha256=digest)
        for name, metrics in (("published_checkpoint", before), ("fixed_3_cycle_mean", after)):
            rows.append({**common, "method": name, **metrics})
        for part, paths in (("train", train), ("test", test)):
            for p in paths:
                all_cells.append({**{k: common[k] for k in ("dataset", "batch", "group")},
                                  "split": part, "source": p.relative_to(repo).as_posix(),
                                  "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
        item = meta.assign(dataset=dataset, group=group, raw=forecast, smooth=adjusted)
        all_pred.append(item)
        print(f"{dataset:4} {group:25} n={len(meta):5} "
              f"RMSE {before['rmse']:.4f}->{after['rmse']:.4f}  "
              f"MAPE {before['mape']:.4f}->{after['mape']:.4f}", flush=True)
    results = pd.DataFrame(rows)
    fields = ["dataset", "batch", "group"]
    comparison = results.loc[results.method.eq("published_checkpoint")].drop(columns="method").merge(
        results.loc[results.method.eq("fixed_3_cycle_mean"), fields + ["rmse", "mape", "macro_rmse", "macro_mape"]],
        on=fields, suffixes=("_raw", "_smooth"), validate="one_to_one",
    )
    for prefix in ("", "macro_"):
        comparison[f"{prefix}both_better"] = (
            (comparison[f"{prefix}rmse_smooth"] < comparison[f"{prefix}rmse_raw"])
            & (comparison[f"{prefix}mape_smooth"] < comparison[f"{prefix}mape_raw"])
        )
    results.to_csv(output / "metrics.csv", index=False)
    comparison.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(all_cells).to_csv(output / "cells.csv", index=False)
    pd.DataFrame(tju_diagnostics).to_csv(output / "tju_checkpoint_diagnostic.csv", index=False)
    pd.concat(all_pred, ignore_index=True).to_csv(output / "test_predictions.csv", index=False)
    (output / "protocol.json").write_text(json.dumps(dict(
        upstream_commit=actual, rule="Three observed cycle predictions from the same cell, chosen on XJTU B1",
        cohorts=len(COHORTS), normalization="Published whole-cell min-max and 3-sigma filtering",
        model="One released PIKAN checkpoint per cohort",
        table_comparison="Table 7.1 averages separate published runs; checkpoint results are a paired ablation",
    ), indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
