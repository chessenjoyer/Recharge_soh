"""Battery splits and features for the historical and causal SoH protocols."""

import ast
import hashlib
from dataclasses import dataclass
import subprocess

import numpy as np
import pandas as pd

from soh.constants import (
    CAUSAL_BLEND_SEARCH_SIGNALS as SIGNALS,
    LIU_COHORTS,
    LIU_MIT,
    LIU_REPO,
    SOH_CYCLE_SCALE,
    SOH_FEATURE_SETS,
    SOH_HISTORY_WINDOW,
    SOH_SEARCH_MODES,
    TABLE71_BLENDS_NAMES,
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_commit(repository, expected):
    command = ["git", "-C", str(repository)]
    actual = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()
    if actual != expected:
        raise ValueError(f"Expected {expected} at {repository}, got {actual}")
    result = subprocess.run([*command, "diff", "--quiet", "HEAD", "--"])
    if result.returncode:
        raise ValueError(f"Tracked files differ from {expected} at {repository}")


def source_assignment(dataset, method, name, *, repo=LIU_REPO):
    module = ast.parse((repo / f"main_our_models_optimize_{dataset}.py").read_text(encoding="utf-8"))
    function = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == method)
    assignment = next(node for node in function.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == name for target in node.targets))
    return ast.literal_eval(assignment.value)


def cell_files(dataset, batch, group, *, repo=LIU_REPO):
    root = repo / f"Data/{dataset} data"
    if dataset == "XJTU":
        files = sorted(root.glob(f"*{group}*.csv"))
        # Match the upstream substring rule, including battery 14 in XJTU 3C.
        held = {path for path in files if "4" in path.name or "8" in path.name}
    elif dataset == "TJU":
        files = sorted((root / group).glob("*.csv"))
        test_ids = source_assignment(dataset, "load_TJU_data", "test_id", repo=repo)[batch]
        held = {path for path in files if path.stem in test_ids}
    elif dataset == "MIT":
        files = [path for sub in LIU_MIT for path in sorted((root / sub).glob("*.csv"))]
        held = {path for path in files if int(path.stem.rsplit("-", 1)[-1]) % 5 == 0}
    else:
        files = sorted(root.glob("*.csv"))
        test_ids = source_assignment(dataset, "load_HUST_data", "test_id", repo=repo)
        held = {path for path in files if path.stem in test_ids}
    train, test = [path for path in files if path not in held], [path for path in files if path in held]
    if not train or not test:
        raise ValueError(f"Empty split {dataset} / {group}")
    return train, test


def cohort_files(label, repo):
    dataset, batch, group, nominal = LIU_COHORTS[TABLE71_BLENDS_NAMES.index(label)]
    train, test = cell_files(dataset, batch, group, repo=repo)
    return train, test, nominal


def offline_minmax(frame, x):
    """Historical feature-only scaler, also used by the released refit."""
    normalized = np.zeros_like(x)
    for ids in frame.groupby("cell", sort=False).indices.values():
        raw = pd.DataFrame(x[ids])
        center = raw.mean()
        spread = raw.std(ddof=0)
        usable = raw.notna().all(axis=1) & (raw.sub(center).abs().le(3 * spread) | spread.eq(0)).all(axis=1)
        bounds = raw.loc[usable] if usable.sum() >= 2 else raw
        low, high = bounds.min(), bounds.max()
        normalized[ids] = (2 * raw.sub(low).div((high - low).where(high - low > 1e-12)) - 1).clip(-1, 1).fillna(0)
    return normalized


def read_sensors(path):
    return pd.read_csv(path, usecols=list(SIGNALS)).loc[:, SIGNALS].replace([np.inf, -np.inf], np.nan)


def relative_age(cycles):
    """Fraction of the complete recorded lifetime. This coordinate is offline only."""
    return cycles / max(cycles[-1], 1)


def feature_matrix(sensors, mode, feature_set="raw"):
    """One row per recorded cycle. The age coordinate always comes last."""
    if mode not in SOH_SEARCH_MODES or feature_set not in SOH_FEATURE_SETS:
        raise ValueError(f"Unknown feature specification: {mode} / {feature_set}")
    if sensors.empty:
        raise ValueError("Missing sensor rows")
    sensors = sensors.loc[:, SIGNALS].replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    age = np.arange(len(sensors), dtype=np.float32)
    if mode != "online":
        scaled = offline_minmax(pd.DataFrame({"cell": np.zeros(len(sensors))}), sensors.to_numpy(dtype=np.float32))
        sensors = pd.DataFrame(scaled, columns=sensors.columns)
    age = 2 * relative_age(age) - 1 if mode == "offline" else age / SOH_CYCLE_SCALE
    blocks = [sensors]
    if feature_set != "raw":
        # Until a channel is first observed, its self-reference is missing.
        anchor = sensors.where(sensors.notna().cumsum().eq(1)).ffill()
        offset = sensors - anchor
        if feature_set == "srl":
            blocks.append(offset)
        else:
            lag = sensors.shift()
            lag.iloc[0] = sensors.iloc[0]
            trend = sensors - sensors.rolling(SOH_HISTORY_WINDOW, min_periods=1).mean()
            blocks.extend((lag, sensors - lag, offset, trend))
    return np.column_stack([*(block.to_numpy(dtype=np.float32) for block in blocks), age])


@dataclass(frozen=True)
class InputScaler:
    lower: np.ndarray
    span: np.ndarray
    median: np.ndarray
    mode: str

    @classmethod
    def fit(cls, x, mode):
        if mode != "online":
            return cls(np.array([]), np.array([]), np.array([]), mode)
        signals = pd.DataFrame(x[:, :len(SIGNALS)])
        lower = signals.min().fillna(0).to_numpy()
        span = signals.max().fillna(0).to_numpy() - lower
        return cls(lower, np.where(span > 1e-12, span, 1.0), signals.median().fillna(0).to_numpy(), mode)

    def transform(self, x):
        if self.mode != "online":
            return x.astype(np.float32, copy=False)
        width = len(SIGNALS)
        blocks = x[:, :-1].reshape(len(x), -1, width)
        # A lag is a level. Differences use the same scale without the min–max translation.
        level_count = 2 if blocks.shape[1] == 5 else 1
        levels = blocks[:, :level_count]
        values = np.where(np.isfinite(levels), levels, self.median)
        levels = 2 * (values - self.lower) / self.span - 1
        offsets = blocks[:, level_count:]
        offsets = np.where(np.isfinite(offsets), offsets, 0) * 2 / self.span
        return np.column_stack((levels.reshape(len(x), -1), offsets.reshape(len(x), -1), x[:, -1])).astype(np.float32)


def targets(paths, nominal):
    return np.concatenate([pd.read_csv(path, usecols=["capacity"]).capacity.to_numpy(dtype=np.float32)
                           for path in paths]) / nominal


def online_cycles(names, source, nominal):
    """Read the online sensor history, labels, cell IDs and original CSV row numbers."""
    paths = [source / "Data" / name for name in names]
    features = [feature_matrix(read_sensors(path), "online", "history") for path in paths]
    ids = np.repeat(names, [len(x) for x in features])
    cycles = np.concatenate([np.arange(len(x)) for x in features])
    return np.concatenate(features), targets(paths, nominal), ids, cycles
