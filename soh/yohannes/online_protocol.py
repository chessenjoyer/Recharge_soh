"""Data identity and split checks shared by the online Yohannes experiments."""

import hashlib
import importlib.util
import json

import numpy as np
import pandas as pd

from soh.yohannes.chemistry_data import FOLDERS
from soh.metrics import pooled_scores


MODES = {"online": "Yohannes · online · до заряда", "after_charge": "Yohannes · online · после заряда"}


def load_author(artifacts):
    author = artifacts / "article_sources/yohannes_pi_ekan"
    spec = importlib.util.spec_from_file_location("yohannes_data", author / "dataloader/dataloader.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    return author, loader


def train_digest(features, rows):
    hashed = hashlib.sha256(features.tobytes())
    hashed.update(pd.util.hash_pandas_object(rows[["cell", "cycle", "target"]], index=False).to_numpy().tobytes())
    return hashed.hexdigest()


def check_rows(rows, reference):
    keys = ["cell", "cycle"]
    pd.testing.assert_frame_equal(rows[keys], reference[keys], check_dtype=False)
    if rows.duplicated(keys).any():
        raise ValueError("Duplicate battery and cycle key")
    np.testing.assert_allclose(rows.target, reference.target, rtol=0, atol=1e-7)


def validation_baselines(results):
    return pd.read_csv(results / "selections/protocol_validation.csv").set_index(["protocol", "group"])


def validation_reference(baselines, artifacts, rows, group, mode):
    """Check only validation rows against the released cohort and baseline."""
    ref = baselines.loc[MODES[mode], group]
    path = artifacts / "yohannes_chemistry_refit/blend_inputs" / f"{group}_{mode}_valid.csv.gz"
    check_rows(rows, pd.read_csv(path))
    if len(rows) != ref.validation_rows or rows.cell.nunique() != ref.validation_cells:
        raise ValueError(f"{group}/{mode}: validation cohort differs from release")
    return ref


def test_baselines(results):
    return pd.read_csv(results / "online_neural_blends/comparisons.csv").set_index(["protocol", "group"])


def test_baseline(baselines, artifacts, rows, group, mode):
    """Check test row identity and reproduce both released baseline metrics."""
    archive = pd.read_csv(artifacts / "soh_yohannes_online_neural_dec01" / group / mode / "predictions.csv.gz")
    check_rows(rows, archive)
    scores = pooled_scores(rows.target, archive.selected)
    published = baselines.loc[MODES[mode], group]
    np.testing.assert_allclose(scores, [published.our_rmse, published.our_mape], rtol=0, atol=3e-5)
    return scores


def read_plans(path):
    plans = json.loads(path.read_text(encoding="utf-8"))
    expected = {(group, mode) for group in FOLDERS for mode in MODES}
    if len(plans) != len(expected) or {(p["group"], p["mode"]) for p in plans} != expected:
        raise ValueError("Expected one frozen plan per dataset and charge mode")
    return plans
