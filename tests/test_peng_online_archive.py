"""Run against the released CSVs and saved ensemble predictions with RECHARGE_ARTIFACTS set."""

import csv
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from soh.peng.data import article_archive, build_features, cell_rows, read_cells, source_bounds, split_paths
from soh.peng.data import author_api
from soh.constants import PROCESSED_RESULTS


def test_online_archive_masks_and_feature_prefixes(tmp_path):
    if "RECHARGE_ARTIFACTS" not in os.environ:
        pytest.skip("Requires the Wang CSVs, Peng code and saved neural blend forecasts")
    root = Path(os.environ["RECHARGE_ARTIFACTS"]).resolve()
    sources = root / "article_sources"
    repo = sources / "peng_srl_soh"
    author = author_api(repo)
    archive, _ = article_archive(repo)
    roster = pd.read_csv(PROCESSED_RESULTS / "selections/peng_test_roster.csv")
    published = {(group, cell): record["rows_kept"][cell]
                 for group, record in archive.items() for cell in record["per_cell"]}
    assert roster.set_index(["group", "cell"], verify_integrity=True).rows.to_dict() == published
    views = ("raw", "history", "srl", "median5")
    groups = batteries = cycles = 0
    for unit, dataset, batch in author.data.FIT_UNITS:
        roster = archive[unit]
        train_paths, test_paths = split_paths(sources / "wang_pinn4soh_full/data", dataset, batch, roster, author)
        assert not set(train_paths).intersection(test_paths)
        train = read_cells(train_paths, roster, author)
        bounds = source_bounds(train)
        with np.load(root / "recharge_full_original_dec01" / unit / "source_scaler.npz") as saved:
            np.testing.assert_array_equal(saved["lower"], bounds[0])
            np.testing.assert_array_equal(saved["span"], bounds[1])
        cells = read_cells(test_paths, roster, author)
        for cell in cells:
            sensors = pd.read_csv(cell.path, usecols=author.data.FEATURE_COLS)
            np.testing.assert_array_equal(cell.rows, np.flatnonzero(np.isfinite(sensors).all(axis=1)))
            with cell.path.open(newline="", encoding="utf-8-sig") as source:
                reader = csv.reader(source)
                header = next(reader)
                label = header.index("capacity")
                copy = tmp_path / cell.path.name
                with copy.open("w", newline="", encoding="utf-8") as dest:
                    writer = csv.writer(dest)
                    writer.writerow(header)
                    for i, record in enumerate(reader):
                        record[label] = ("nan", "-999", "999")[i % 3]
                        writer.writerow(record)
            altered, = read_cells([copy], roster, author)
            np.testing.assert_array_equal(altered.rows, cell.rows)
            np.testing.assert_array_equal(altered.X, cell.X)
            cut = len(cell.rows) // 2
            assert 0 < cut < len(cell.rows)
            altered.X[cut:] = cell.X[cut:] + 1000 * bounds[1]
            before = build_features([cell], *bounds, views, author)
            after = build_features([altered], *bounds, views, author)
            prefix = replace(cell, X=cell.X[:cut], rows=cell.rows[:cut])
            truncated = build_features([prefix], *bounds, views, author)
            np.testing.assert_array_equal(before["raw"][:, :-1], 2 * (cell.X - bounds[0]) / bounds[1] - 1)
            for view in views:
                np.testing.assert_array_equal(before[view][:cut], after[view][:cut])
                np.testing.assert_array_equal(before[view][:cut], truncated[view])
                assert not np.array_equal(before[view][cut], after[view][cut])
        forecasts = pd.read_csv(root / "soh_peng_neural_blends_dec01" / unit / "test_predictions.csv.gz",
                                usecols=["cell", "original_row", "seed"])
        names, rows = cell_rows(cells)
        assert set(forecasts.seed) == set(range(5))
        for _, frame in forecasts.groupby("seed"):
            np.testing.assert_array_equal(frame.cell, names)
            np.testing.assert_array_equal(frame.original_row, rows)
        groups += 1
        batteries += len(cells)
        cycles += len(rows)
    assert (groups, batteries, cycles) == (11, 82, 68119)
