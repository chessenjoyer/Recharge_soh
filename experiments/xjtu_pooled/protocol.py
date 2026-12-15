"""Original Peng battery splits with a shared, train-fitted XJTU feature protocol."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from soh.peng.data import (article_archive, author_api, build_features, cell_rows, read_cells,
                           source_bounds, source_folds, split_paths, targets)


GROUPS = ("XJTU-2C", "XJTU-3C", "XJTU-R2.5", "XJTU-R3", "XJTU-RW", "XJTU-satellite")
MODES = ("separate", "pooled_blind", "pooled_tagged")
NOMINAL_AH = 2.
KEY = ["group", "cell", "original_row"]


class Protocol:
    def __init__(self, artifacts):
        sources = Path(artifacts).resolve() / "article_sources"
        repo = sources / "peng_srl_soh"
        self.api = author_api(repo)
        rosters, _ = article_archive(repo)
        self.rosters = {g: rosters[g] for g in GROUPS}
        self.development, self.heldout, self.group_of, self.fold_of = {}, {}, {}, {}
        for group, dataset, batch in self.api.data.FIT_UNITS:
            if group not in GROUPS:
                continue
            roster = self.rosters[group]
            dev, test = split_paths(sources / "wang_pinn4soh_full/data", dataset, batch, roster, self.api)
            for path in [*dev, *test]:
                if path.stem in self.group_of:
                    raise ValueError(f"Duplicated battery across regimes: {path.stem}")
                self.group_of[path.stem] = group
            self.development[group] = read_cells(dev, roster, self.api)
            self.heldout[group] = test
            # Verify local battery folds against the pre-existing Peng experiment when available.
            manifest = Path(artifacts) / "soh_peng_full_20261201" / group / "selection.json"
            expected = json.loads(manifest.read_bytes())["folds"] if manifest.is_file() else None
            for fold, (source, valid) in enumerate(source_folds(self.development[group])):
                if expected is not None and ([c.cell_id for c in source] != expected[fold]["source"]
                        or [c.cell_id for c in valid] != expected[fold]["valid"]):
                    raise ValueError(f"Development split differs in {group}")
                for cell in valid:
                    self.fold_of[cell.cell_id] = fold
        if len(self.fold_of) != 42 or sum(map(len, self.heldout.values())) != 13:
            raise ValueError("Unexpected XJTU roster")

    def manifest(self):
        return {g: {"development": {c.cell_id: self.fold_of[c.cell_id] for c in self.development[g]},
                    "test": [p.stem for p in self.heldout[g]]} for g in GROUPS}

    def split(self, fold):
        if fold is None:
            return self.development, {g: read_cells(self.heldout[g], self.rosters[g], self.api) for g in GROUPS}
        source = {g: [c for c in cells if self.fold_of[c.cell_id] != fold]
                  for g, cells in self.development.items()}
        valid = {g: [c for c in cells if self.fold_of[c.cell_id] == fold]
                 for g, cells in self.development.items()}
        return source, valid

    def rows(self, cells):
        ids, offsets = cell_rows(cells)
        return pd.DataFrame({"group": [self.group_of[c] for c in ids], "cell": ids, "original_row": offsets})

    def design(self, source, query, tagged):
        if {c.cell_id for c in source} & {c.cell_id for c in query}:
            raise ValueError("Query battery in training pool")
        bounds = source_bounds(source)
        def transform(cells):
            x = build_features(cells, *bounds, ("history",), self.api, age_last=False)["history"]
            if x.shape[1] != 81 or not np.isfinite(x).all():
                raise ValueError("Expected 81 finite causal Peng features")
            regime = np.array([self.group_of[c] for c in cell_rows(cells)[0]])
            indicators = regime[:, None] == GROUPS if tagged else np.zeros((len(x), len(GROUPS)))
            return np.column_stack((x, indicators))
        return transform(source), targets(source, NOMINAL_AH), cell_rows(source)[0], transform(query)


def flatten(groups):
    return [cell for group in GROUPS for cell in groups[group]]
