"""Align Peng model predictions by cell and cycle and load cell-level validation folds."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from soh.peng.data import (
    article_archive,
    author_api,
    cell_rows,
    nominal_capacity,
    read_cells,
    source_bounds,
    source_folds,
    split_paths,
    targets,
    training_context,
)
from soh.peng.history import KEY, align
from soh.sequence_models import WindowFold, trailing_windows
from soh.causal_capacity import charge_views


def window_fold(source, query, author, seed, expected, nominal=2.):
    source_ids, cycles = cell_rows(source)
    query_ids, _ = cell_rows(query)
    if set(source_ids) & set(query_ids):
        raise ValueError("Battery overlap")
    bounds = source_bounds(source)
    x, q = [charge_views(group, *bounds)["raw"] for group in (source, query)]
    y = targets(source, nominal)
    indices, _ = training_context(author, y, seed, expected)
    return WindowFold(trailing_windows(x, source_ids), y, source_ids, cycles, indices,
                      trailing_windows(q, query_ids))


def row_index(cells):
    return pd.MultiIndex.from_arrays(cell_rows(cells), names=KEY)


@dataclass
class PengGroup:
    name: str
    api: object
    roster: dict
    nominal: float
    train: list
    test_paths: list
    reference: Path
    tabular: Path
    neural: Path
    original: dict
    tabm: str
    folds: list

    def validation_frame(self, models, predict_new):
        key = row_index(self.train)
        truth = targets(self.train, self.nominal)
        frame = align(pd.read_csv(self.reference / "oof_predictions.csv.gz"), key, truth)
        tab = align(pd.read_csv(self.tabular / "oof.csv.gz"), key, truth)
        frame[self.tabm] = tab[self.tabm]
        for name, width in self.original["widths"].items():
            if name in models:
                frame[name] = np.load(self.neural / f"{name}_{width}_oof.npy", allow_pickle=False)
        for (source, valid), fold in zip(source_folds(self.train), self.folds, strict=True):
            if [c.cell_id for c in source] != fold["source"] or [c.cell_id for c in valid] != fold["valid"]:
                raise ValueError(f"Validation battery mismatch in {self.name}")
            predictions = predict_new(source, valid, self.api, 0, fold, self.nominal, models)
            valid_rows = row_index(valid)
            for name, values in predictions.items():
                frame.loc[valid_rows, name] = values
        subset = frame[["target", *models]]
        if not np.isfinite(subset).all().all():
            raise ValueError(f"Incomplete validation matrix in {self.name}")
        return subset

    def test_frames(self, models, predict_new):
        heldout = read_cells(self.test_paths, self.roster, self.api)
        key, truth = row_index(heldout), targets(heldout, self.nominal)
        contexts = json.loads((self.reference / "contexts.json").read_bytes())
        tables = [pd.read_csv(folder / "test_predictions.csv.gz")
                  for folder in (self.reference, self.tabular, self.neural)]
        for seed in range(5):
            frame, tab, neural = [align(data.loc[data.seed == seed], key, truth) for data in tables]
            frame[self.tabm] = tab.tabm
            for name in self.original["widths"]:
                if name in models:
                    frame[name] = neural[name]
            predictions = predict_new(self.train, heldout, self.api, seed, contexts[str(seed)], self.nominal, models)
            for name, values in predictions.items():
                frame[name] = values
            frame["target"] = truth
            yield seed, frame, neural.selected


def load_groups(artifacts, names=None, run_dir=None):
    """Read a full_run output, or the three published run directories in artifacts."""
    if run_dir is None:
        reference = artifacts / "soh_peng_full_20261201"
        tabular = artifacts / "soh_peng_tabm_20261201"
        neural_run = artifacts / "soh_peng_neural_blends_dec01"
    else:
        reference = run_dir / "peng"
        tabular = run_dir / "tabm"
        neural_run = run_dir / "peng_neural"
    sources = artifacts / "article_sources"
    repo = sources / "peng_srl_soh"
    api = author_api(repo.resolve())
    archive, _ = article_archive(repo)
    groups = {name: (dataset, batch) for name, dataset, batch in api.data.FIT_UNITS}
    if names is None:
        names = list(groups)
    for name in names:
        ref, tab, neural = reference / name, tabular / name, neural_run / name
        ds, batch = groups[name]
        roster = archive[name]
        train, test = split_paths(sources / "wang_pinn4soh_full/data", ds, batch, roster, api)
        folds = json.loads((ref / "selection.json").read_bytes())["folds"]
        if folds != json.loads((tab / "folds.json").read_bytes()):
            raise ValueError(f"TabM fold mismatch in {name}")
        yield PengGroup(name, api, roster, nominal_capacity(ds, batch, api), read_cells(train, roster, api),
                        test, ref, tab, neural, json.loads((neural / "blend.json").read_bytes()),
                        json.loads((tab / "source_refit.json").read_bytes())["tabm"], folds)
