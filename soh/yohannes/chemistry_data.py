"""Reconstruct the eight published splits and aligned cycle-level prediction tasks."""

import ast
from types import SimpleNamespace

import numpy as np
import pandas as pd


FOLDERS = {
    "NCM": "XJTU (NCM)", "NCA": "TJU (NCA)", "NCM_NCA": "TJU (NCM_NCA)",
    "LCO": "CALCE (LCO)", "NCM_LCO": "HNEI (NCM_LCO)", "LFP": "SNL (LFP)",
    "NA-ion": "NA-ion", "Stanford": "Stanford (NCA)",
}
SIGNALS = ["ChargingTime", "VoltageSlope", "VoltageStd", "VoltageKurtosis",
           "VoltageSkewness", "VoltageEntropy", "VoltageCurvature"]
SPLITS = ("train", "valid", "test")
PUBLISHED_WINDOW = "PS-BO Window Selected"


def build_split(author, group, mode, loader, window=PUBLISHED_WINDOW, *, parts=SPLITS):
    """Scale the requested splits by the training cells' 1st and 99th percentiles."""
    if "train" not in parts or not set(parts).issubset(SPLITS):
        raise ValueError("Request train for scaling and only known data partitions")
    directory = author / "DataSet" / FOLDERS[group] / window
    config = loader.get_dataset_config(group, dataset_dir=directory)
    processor = loader.DataProcessor(SimpleNamespace(normalization_method="min-max"))
    split = dict(zip(SPLITS, loader.perform_cell_split(config)))
    ids = [cell for cells in split.values() for cell in cells]
    if len(set(ids)) != len(ids):
        raise ValueError("Battery overlap")
    files = {p.stem.lower(): p for p in directory.glob("*.csv")}
    raw, meta = {}, {}
    for part, cells in split.items():
        if part not in parts:
            continue
        xs, metadata = [], []
        for cell in cells:
            df = pd.read_csv(files[cell.lower()]).apply(pd.to_numeric, errors="raise")
            if df.columns[:-1].tolist() != SIGNALS or not np.isfinite(df.to_numpy()).all():
                raise ValueError(f"{cell}: malformed rows require explicit alignment")
            q = config.get("cell_nominal_capacities", {}).get(cell, config["nominal_capacity"])
            if mode == "offline":
                frame = processor.process_cell_df_raw(df, q, config["is_already_normalized"])
                # The authors score the first cycle of each pair, so the last cycle has no score.
                if part != "train":
                    frame = frame.iloc[:-1]
                data = frame[SIGNALS]
                index = frame.cycle_index.to_numpy(int)
                target = frame.iloc[:, -1].to_numpy()
            elif mode == "online":
                # Pair features from cycle t-1 with the target at cycle t.
                data = df.iloc[:-1, :-1]
                index = np.arange(1, len(df))
                target = df.iloc[1:, -1].to_numpy() / (q or 1.0)
            elif mode == "after_charge":
                data = df.iloc[:, :-1]
                index = np.arange(len(df))
                target = df.iloc[:, -1].to_numpy() / (q or 1.0)
            else:
                raise ValueError(mode)
            values = data.to_numpy()
            fast = data.ewm(span=5, adjust=False).mean().to_numpy()
            slow = data.ewm(span=25, adjust=False).mean().to_numpy()
            xs.append(np.column_stack([values, fast, slow, slow - values[0], index]))
            metadata.append(pd.DataFrame({"cell": cell, "cycle": index,
                                          "target": target.astype(np.float32)}))
        raw[part] = np.vstack(xs)
        meta[part] = pd.concat(metadata, ignore_index=True)
    lo, hi = np.quantile(raw["train"], [0.01, 0.99], axis=0)
    width = hi - lo
    width[width < 1e-18] = 1.0
    x = {part: np.clip(2 * (values - lo) / width - 1, -5, 5).astype(np.float32)
         for part, values in raw.items()}
    return x, meta, split


def load_reference(author, group, meta, split):
    tag = "Stanford_NCA" if group == "Stanford" else group
    folder = author / "Results/SOH_estimation/IAW_PI_EKAN_SOH" / tag
    reference, archived_truth = [], None
    for run in range(1, 11):
        exp = folder / f"Experiment_{run}"
        rows = (exp / "logs").read_text(encoding="utf-8").splitlines()
        for part, marker in zip(SPLITS, ("TRAIN  cells", "VAL    cells", "TEST   cells")):
            line, = [row for row in rows if marker in row]
            if ast.literal_eval(line.split(": ", 1)[1]) != split[part]:
                raise ValueError(f"{group} run {run}: cell assignment mismatch")
        truth = np.load(exp / "true_label.npy", allow_pickle=False).ravel()
        if archived_truth is None:
            archived_truth = truth
        else:
            np.testing.assert_array_equal(archived_truth, truth)
        pred = np.load(exp / "pred_label.npy", allow_pickle=False).ravel()
        if pred.shape != truth.shape or not np.isfinite(pred).all():
            raise ValueError(f"{group} run {run}: invalid reference predictions")
        reference.append(pred)
    return archived_truth, np.asarray(reference), np.array_equal(archived_truth, meta.target)
