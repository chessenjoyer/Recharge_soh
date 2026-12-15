"""Shared source checks and metric alignment for the release commands."""

import hashlib

import numpy as np
import pandas as pd

from soh.constants import REPLAY_METRICS, REPLAY_TARGET_KEY
from soh.cycle_data import verify_commit
from soh.liu.pikan_table71 import author_metric_audit


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics_on_liu(part, forecast):
    keyed = forecast.set_index(REPLAY_TARGET_KEY, verify_integrity=True).prediction
    aligned = keyed.loc[pd.MultiIndex.from_frame(part[REPLAY_TARGET_KEY])].to_numpy()
    if not np.isfinite(aligned).all():
        raise ValueError("Non-finite prediction on a Liu test row")
    score = author_metric_audit(part.dataset.iat[0], part.target.to_numpy(np.float32), aligned)
    return aligned, [score[f"author_{name}"] for name in REPLAY_METRICS], score["author_excluded_rows"]
