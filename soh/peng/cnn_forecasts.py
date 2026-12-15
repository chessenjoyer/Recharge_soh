"""Read and align stored CNN forecasts against the original per-cell rows."""

import numpy as np
import pandas as pd

from soh.peng.history import KEY, align
from soh.peng.run_data import load_groups


CNN = ("cnn_transformer", "cnn_cbam_transformer")


def add_cnn(frame, paths, expected_cells):
    """Match saved forecasts by battery and original CSV row, checking each split."""
    parts = []
    for path, batteries in zip(paths, expected_cells, strict=True):
        with np.load(path, allow_pickle=False) as archive:
            part = pd.DataFrame({k: archive[k] for k in [*KEY, "target", *CNN]})
        if set(part.cell) != set(batteries):
            raise ValueError(f"Different battery roster in {path}")
        parts.append(part)
    heads = align(pd.concat(parts), frame.index, frame.target.to_numpy())
    return frame.join(heads[list(CNN)], validate="one_to_one")


def validation_frames(artifacts, forecasts, baseline):
    """Yield one aligned out-of-fold matrix per group for validation-only selection."""
    for group in load_groups(artifacts):
        frame, old, recipe = baseline.validation(group)
        paths = [forecasts / group.name / f"fold_{k}.npz" for k in range(len(group.folds))]
        frame = add_cnn(frame, paths, [fold["valid"] for fold in group.folds])
        yield group, frame, old, recipe
