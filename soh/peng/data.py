"""Cell splits and online features for Peng et al., Table 10."""

from dataclasses import dataclass
from functools import cache
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from soh.constants import SOH_FEATURE_SETS, SOH_SEARCH_FOLDS, WANG_DATA_COMMIT, XJTU_PENG2026_BENCHMARK_AUTHOR

FEATURE_VIEWS = SOH_FEATURE_SETS


@cache
def author_api(source=XJTU_PENG2026_BENCHMARK_AUTHOR):
    if not (source / "battery_lab" / "data_adapters.py").is_file():
        raise FileNotFoundError(f"Missing Peng source in {source}. See experiments/soh/README.md.")
    sys.path.insert(0, str(source))
    try:
        from battery_lab import data_adapters
        from battery_lab.protocols import CONTEXT_CAP, subsample_context
        from experiments.bexp50_linear_baseline import MODELS, assemble, build_xy, evaluate
    finally:
        sys.path.remove(str(source))
    return SimpleNamespace(data=data_adapters, context_cap=CONTEXT_CAP, subsample=subsample_context,
                           models=MODELS, assemble=assemble, build_xy=build_xy, evaluate=evaluate)


@dataclass
class Cell:
    cell_id: str
    path: Path
    X: np.ndarray
    rows: np.ndarray


def source_folds(cells):
    """Hold out each training cell once, preserving file order within each split."""
    names = [cell.cell_id for cell in cells]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate source battery ID')
    for train, validation in GroupKFold(SOH_SEARCH_FOLDS).split(cells, groups=names):
        yield [cells[i] for i in train], [cells[i] for i in validation]


def article_archive(root):
    """Load the published test cells and lowest RMSE per group in Table 10."""
    directory = root / "results/battery"
    with (directory / "bexp60_strict_tabpfn_cpu.jsonl").open(encoding="utf-8") as source:
        records = (json.loads(line) for line in source)
        splits = {row["unit"]: row for row in records if row["view"] == "raw" and row["seed"] == 0}
    tabpfn = json.loads((directory / "bexp60_strict_tabpfn_cpu_summary.json").read_bytes())["per_unit"]
    classical = json.loads((directory / "bexp56_strict_rerun_summary.json").read_bytes())["per_unit"]
    names = {"gbdt": "GBDT", "ridge": "Ridge"}
    output = {}
    for unit, items in tabpfn.items():
        scores = {f"TabPFN {view}": 100 * record["median"] for view, record in items.items()}
        for key, record in classical[unit].items():
            model, view = key.split("|")
            scores[f"{names[model]} {view}"] = 100 * record["median"]
        best = min(scores, key=scores.get)
        output[unit] = {"peng_best_model": best, "peng_best_rmse_pp": scores[best],
                        "peng_tabpfn_raw_rmse_pp": scores["TabPFN raw"]}
    return splits, output


def split_paths(root, dataset, batch, archived, author):
    folder = root / f"{dataset} data"
    if dataset == "TJU":
        folder /= author.data.TJU_BATCHES[int(batch)]
    paths = [path for path in sorted(folder.rglob("*.csv")) if path.stem in archived["rows_kept"]]
    if len(paths) != len(archived["rows_kept"]) or {p.stem for p in paths} != set(archived["rows_kept"]):
        raise ValueError(f"Published battery roster differs in {archived['unit']}")
    return ([p for p in paths if p.stem not in archived["per_cell"]],
            [p for p in paths if p.stem in archived["per_cell"]])


def read_cells(paths, archived, author):
    """Keep the CSV row index of each complete sensor record."""
    columns = author.data.FEATURE_COLS
    cells = []
    for path in paths:
        raw = pd.read_csv(path, usecols=columns).loc[:, columns].to_numpy(dtype=float)
        rows = np.flatnonzero(np.isfinite(raw).all(axis=1))
        expected_rows = archived["rows_kept"][path.stem]
        first = archived["first_record_index"][path.stem]
        if len(rows) == 0 or len(rows) != expected_rows or rows[0] != first:
            raise ValueError(f"Retained sensor rows differ from Peng's archive in {path.name}")
        cells.append(Cell(path.stem, path, raw[rows], rows))
    return cells


def targets(cells, nominal):
    """Return capacity as a fraction of nominal capacity, aligned with the retained sensor rows."""
    capacities = [pd.read_csv(c.path, usecols=["capacity"]).capacity.to_numpy()[c.rows] for c in cells]
    y = np.concatenate(capacities) / nominal
    if not (np.isfinite(y).all() and (y > 0).all()):
        raise ValueError("Invalid retained capacity")
    return y


def nominal_capacity(dataset, batch, author):
    if dataset == "TJU":
        return author.data.TJU_NOMINAL[batch]
    return {"XJTU": 2.0, "HUST": 1.1, "MIT": 1.1}[dataset]


def source_bounds(cells):
    """Return the training minimum and range per feature, using 1 for constant features."""
    pooled = np.concatenate([c.X for c in cells])
    lower = pooled.min(axis=0)
    span = pooled.max(axis=0) - lower
    return lower, np.where(span == 0, 1.0, span)


def early_reference_delta(values, k=5):
    """Subtract the median of the first min(k, t+1) observations of this cell."""
    if k < 1 or not len(values):
        raise ValueError("Expected a positive reference length and a nonempty battery")
    delta = np.empty_like(values, dtype=float)
    warmup = min(k, len(values))
    for t in range(warmup):
        delta[t] = values[t] - np.median(values[:t + 1], axis=0)
    if warmup < len(values):
        delta[warmup:] = values[warmup:] - np.median(values[:warmup], axis=0)
    return delta


def build_features(cells, lower, span, views, author, *, age_last=True):
    """Scale each cell with training bounds. Set age_last=False for Peng's column order."""
    normalized = [2 * (cell.X - lower) / span - 1 for cell in cells]
    age = len(author.data.FEATURE_COLS)
    matrices = {}
    for view in views:
        if view == "median5":
            values = np.concatenate([np.column_stack((author.build_xy(x, "raw", "scaled200"),
                                                      early_reference_delta(x))) for x in normalized])
        else:
            values = np.concatenate([author.build_xy(x, view, "scaled200") for x in normalized])
        # The physics loss differentiates with respect to the last column.
        if age_last:
            values = np.column_stack((values[:, :age], values[:, age + 1:], values[:, age]))
        matrices[view] = values
    return matrices


def cell_rows(cells):
    return np.repeat([c.cell_id for c in cells], [len(c.rows) for c in cells]), np.concatenate([c.rows for c in cells])


def training_context(author, labels, seed, expected=None):
    """Sample training cycles and check the row hash when a reference is available."""
    indices, _ = author.subsample(np.arange(len(labels)), labels, author.context_cap, seed)
    digest = hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
    record = {"rows": len(indices), "sample_sha256": digest}
    if expected is not None and (digest != expected["sample_sha256"]
                                 or len(indices) != expected.get("rows", len(indices))):
        raise ValueError("Training context differs from the published split")
    return indices, record


def context_features(source, query, author, seed, context, nominal, views):
    """Fit the scaler on source cells and match the archived subsample exactly."""
    if {c.cell_id for c in source} & {c.cell_id for c in query}:
        raise ValueError("Training and evaluation batteries overlap")
    y = targets(source, nominal)
    indices, _ = training_context(author, y, seed, context)
    bounds = source_bounds(source)
    train = build_features(source, *bounds, views, author, age_last=False)
    evaluation = build_features(query, *bounds, views, author, age_last=False)
    return {name: x[indices] for name, x in train.items()}, y[indices], evaluation
