"""First 0.1 Ah of a raw XJTU charge, resampled on a capacity grid (Li et al., 2026)."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat


def initial_charge(record, window_ah=0.1, points=24):
    """Return voltage, current and elapsed seconds up to the first threshold crossing."""
    time = np.asarray(record["relative_time_min"], dtype=float) * 60
    voltage = np.asarray(record["voltage_V"], dtype=float)
    current = np.asarray(record["current_A"], dtype=float)
    if not (len(time) == len(voltage) == len(current)):
        raise ValueError("Inconsistent lengths within the MAT record")
    if window_ah <= 0 or points < 2:
        raise ValueError("A positive charge increment and at least two grid points are required")
    start = None
    capacity = [0.0]
    for i, amperes in enumerate(current):
        if not np.isfinite([amperes, voltage[i], time[i]]).all() or amperes < -0.04:
            return None
        if start is None:
            if amperes > 0.04:
                start = i
            continue
        elapsed = time[i] - time[i - 1]
        if elapsed <= 0 or amperes <= 0.04:
            return None
        capacity.append(capacity[-1] + elapsed * (amperes + current[i - 1]) / 7200)
        if capacity[-1] >= window_ah - 1e-12:
            segment = slice(start, i + 1)
            grid = np.linspace(0, window_ah, points)
            signals = voltage[segment], current[segment], time[segment] - time[start]
            return np.column_stack([np.interp(grid, capacity, signal) for signal in signals])
    return None


def extract_curves(archive, alignment, output):
    """Use the published project row-to-MAT map only to match cycles, never as input."""
    mapping = pd.read_csv(alignment)
    curves, ids, rows = [], [], []
    with ZipFile(archive) as source:
        for name, group in mapping.groupby("source", sort=True):
            records = loadmat(BytesIO(source.read(name)), variable_names=["data"],
                              simplify_cells=True)["data"]
            cell = Path(name).stem
            for row in group.itertuples():
                curve = initial_charge(records[row.mat_index])
                if curve is None:
                    raise ValueError(f"{cell}, MAT cycle {row.mat_index}: incomplete initial charge")
                curves.append(curve)
                ids.append(cell)
                rows.append(row.cycle)
            del records
            print(f"{cell}: {len(group)} charge prefixes", flush=True)
    np.savez_compressed(output, signals=np.asarray(curves, dtype=np.float32),
                        cell=np.asarray(ids), original_row=np.asarray(rows))
