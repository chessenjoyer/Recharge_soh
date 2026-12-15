"""SoH errors by cycle and by cell."""

import numpy as np
import pandas as pd


def pooled_scores(target, prediction):
    """Return RMSE in percentage points and MAPE in percent, weighting cycles equally."""
    truth = np.asarray(target, dtype=float)
    forecast = np.asarray(prediction, dtype=float)
    if truth.ndim != 1 or truth.shape != forecast.shape or not len(truth):
        raise ValueError("Expected a non-empty pair of aligned one-dimensional arrays")
    if not (np.isfinite(truth).all() and np.isfinite(forecast).all() and (truth > 0).all()):
        raise ValueError("Pooled scores require finite forecasts and finite positive SoH labels")
    error = forecast - truth
    return 100 * np.sqrt(np.mean(error**2)), 100 * np.mean(np.abs(error) / truth)


def pool_error_summaries(parts):
    """Combine disjoint batches by cycle count, squaring RMSE before averaging."""
    counts = parts["rows"].to_numpy(dtype=float)
    if not len(counts) or not np.isfinite(counts).all() or (counts <= 0).any() or (counts != np.floor(counts)).any():
        raise ValueError("Expected a positive integer cycle count in each part")
    errors = parts[["rmse_pp", "mape_pct"]].to_numpy(dtype=float)
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Expected finite nonnegative RMSE and MAPE in each part")
    return pd.Series(dict(rows=int(counts.sum()),
                          rmse_pp=np.sqrt(np.average(errors[:, 0]**2, weights=counts)),
                          mape_pct=np.average(errors[:, 1], weights=counts)))


def summarize(cells, y, prediction):
    """Return macro scores and a per-cell table. Each cell has the same weight."""
    indices = [part.index for part in (cells, y, prediction) if isinstance(part, pd.Series)]
    if any(not idx.equals(indices[0]) for idx in indices[1:]):
        raise ValueError("Battery IDs, targets and forecasts have different row indices")
    cells, y, prediction = np.asarray(cells), np.asarray(y), np.asarray(prediction)
    if y.ndim != 1 or y.shape != prediction.shape or y.shape != cells.shape:
        raise ValueError("Expected aligned one-dimensional battery IDs, targets and forecasts")
    if pd.isna(cells).any():
        raise ValueError("Missing battery ID for macro scores")
    if not np.isfinite(prediction).all():
        raise ValueError("Non-finite SoH predictions")
    keep = np.isfinite(y) & (y > 0)
    error = prediction[keep].astype(float) - y[keep]
    if not keep.any():
        raise ValueError("No finite positive SoH labels to score")
    per_cell = pd.DataFrame({
        "cell": cells[keep],
        "squared_error": error ** 2,
        "relative_error": np.abs(error) / y[keep],
    }).groupby("cell", sort=True).agg(rows=("squared_error", "size"),
                                    mse=("squared_error", "mean"),
                                    mape_pct=("relative_error", "mean"))
    per_cell["rmse_pp"] = 100 * np.sqrt(per_cell.pop("mse"))
    per_cell["mape_pct"] *= 100
    metrics = {
        "scored_rows": int(keep.sum()),
        "macro_rmse_pp": float(per_cell.rmse_pp.mean()),
        "macro_mape_pct": float(per_cell.mape_pct.mean()),
    }
    return metrics, per_cell.reset_index()
