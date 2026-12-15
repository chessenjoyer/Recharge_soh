"""Align original 2C charges to PIKAN rows and estimate SoH from charge only."""

from argparse import ArgumentParser
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.io import loadmat
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts
from soh.liu.pikan_author_honest_blends import smooth
from soh.liu.pikan_causal_blend_search import scoreable
from soh.liu.transfer_models import data_for, save_oof
from soh.liu.pikan_xjtu_batch_improvement import dataset
from soh.liu.pikan_group_ensembles import write_json
from soh.constants import (
    LIU_REPO as REPO,
    XJTU_B1_CHARGE_CURVES_ARCHITECTURES as ARCHITECTURES,
    XJTU_B1_CHARGE_CURVES_ARTIFACT as ARTIFACT,
    XJTU_B1_CHARGE_CURVES_FOLDER as FOLDER,
    XJTU_B1_CHARGE_CURVES_LABEL as LABEL,
    XJTU_B1_CHARGE_CURVES_POLICIES as POLICIES,
    XJTU_B1_CHARGE_CURVES_SEEDS as SEEDS,
    XJTU_B1_CHARGE_CURVES_SNAPSHOTS as SNAPSHOTS,
)


def charge_signals(record):
    time = np.asarray(record["relative_time_min"], dtype=float) * 60
    voltage = np.asarray(record["voltage_V"], dtype=float)
    current = np.asarray(record["current_A"], dtype=float)
    discharge = np.flatnonzero(current < -.04)
    stop = int(discharge[0]) if len(discharge) else len(current)
    charging = np.flatnonzero(current[:stop] > .04)
    if not len(charging):
        return None
    start = int(charging[0])
    gaps = np.flatnonzero(np.diff(charging) != 1)
    stop = int(charging[gaps[0]] + 1) if len(gaps) else int(charging[-1] + 1)
    time, voltage, current = time[start:stop], voltage[start:stop], current[start:stop]
    if len(time) < 100 or not np.isfinite(np.stack([time, voltage, current])).all() or np.any(np.diff(time) < 0):
        return None
    time = time - time[0]
    cv = (current < .5) & (current > .09)
    if cv.sum() < 50 or current.max() < 3.9:
        return None
    indices = np.flatnonzero(cv)
    fingerprint = (time[indices[-1]] - time[indices[0]], float(current[cv].mean()), float(current[cv].std()))
    charge = cumulative_trapezoid(current, time, initial=0.) / 3600
    energy = cumulative_trapezoid(current * voltage, time, initial=0.) / 3600
    phase = int(np.flatnonzero(current > 3.9)[-1])
    grid = np.linspace(0, time[-1], 128)
    trace = np.stack([np.interp(grid, time, field) for field in (voltage, current, charge, energy)])
    summaries = np.array([charge[-1], energy[-1], charge[phase], time[phase], time[-1], voltage[0],
                          time[indices[-1]] - time[indices[0]], float(current[cv].mean())])
    return fingerprint, trace, summaries


def align(fingerprints, reference):
    # Every CSV row is assigned in order. Extra raw cycles may be skipped.
    bounds = np.array([9., .003, .003])
    deviation = np.abs(reference[:, None, :] - fingerprints[None, :, :]) / bounds
    distance = np.sum(deviation ** 2, axis=2)
    distance[(deviation > 1).any(axis=2)] = np.inf
    best = np.full((len(reference), len(fingerprints)), np.inf)
    parents = np.full(best.shape, -1, dtype=int)
    best[0] = distance[0]
    for row in range(1, len(reference)):
        minimum, previous = np.inf, -1
        for pos, old in enumerate(best[row - 1, :-1], start=1):
            if old < minimum:
                minimum, previous = old, pos - 1
            if np.isfinite(distance[row, pos]) and np.isfinite(minimum):
                best[row, pos] = distance[row, pos] + minimum
                parents[row, pos] = previous
        if not np.isfinite(best[row]).any():
            raise ValueError(f"No full ordered match after CSV row {row}")
    row_idx = len(reference) - 1
    result = np.empty(len(reference), dtype=int)
    result[-1] = int(np.argmin(best[-1]))
    while row_idx > 0:
        result[row_idx - 1] = parents[row_idx, result[row_idx]]
        row_idx -= 1
    assert np.all(np.diff(result) > 0)
    return result


def prepare(archive, cohort):
    held, held_views, _ = dataset(LABEL, test=True)
    panel = pd.concat((cohort.frame.drop(columns="target"), held), ignore_index=True)
    traces, summaries, rows = [], [], []
    with ZipFile(archive) as source:
        for cell, group in panel.groupby("cell", sort=False):
            stem = Path(cell).stem
            filename, = [name for name in source.namelist() if name.endswith(f"/Batch-1/{stem}.mat")]
            payload = source.read(filename)
            records = loadmat(BytesIO(payload), variable_names=["data"], simplify_cells=True)["data"]
            available = [(i, charge_signals(record)) for i, record in enumerate(records)]
            usable = [(i, values) for i, values in available if values is not None]
            fingerprints = np.array([values[0] for _, values in usable])
            views = cohort.views if cell in cohort.folds else held_views
            split = cohort.frame if cell in cohort.folds else held
            reference = views["CatBoost_raw"][split.cell.eq(cell), :]
            try:
                matched = align(fingerprints, reference[:, [13, 8, 9]])
            except ValueError as error:
                raise ValueError(f"{stem}: {error}") from error
            for cycle, idx in zip(group.cycle, matched, strict=True):
                original, values = usable[idx]
                rows.append(dict(cell=cell, cycle=cycle, mat_index=original, source=filename,
                                 duration_delta_s=float(values[0][0] - reference[cycle, 13]),
                                 mean_current_delta_a=float(values[0][1] - reference[cycle, 8]),
                                 std_current_delta_a=float(values[0][2] - reference[cycle, 9])))
                traces.append(values[1])
                summaries.append(values[2])
            print(f"{stem}: aligned {len(matched)}/{len(group)} cycle rows against {len(records)} raw records", flush=True)
    mapping = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(panel[["cell", "cycle"]], mapping[["cell", "cycle"]])
    mapping.to_csv(FOLDER / "charge_alignment.csv", index=False)
    np.savez_compressed(ARTIFACT, cell=mapping.cell.to_numpy(dtype=str), cycle=mapping.cycle,
                        trace=np.asarray(traces, dtype=np.float32), summary=np.asarray(summaries, dtype=np.float32))


def audit_alignment(archive, cohort):
    mapping = pd.read_csv(FOLDER / "charge_alignment.csv")
    development = mapping.loc[mapping.cell.isin(cohort.folds)]
    records = []
    with ZipFile(archive) as source:
        for cell, rows in development.groupby("cell"):
            stream = BytesIO(source.read(rows.source.iloc[0]))
            summary = loadmat(stream, variable_names=["summary"], simplify_cells=True)["summary"]
            raw_capacity = np.asarray(summary["discharge_capacity_Ah"])[rows.mat_index.to_numpy()]
            label = pd.read_csv(REPO / "Data" / cell, usecols=["capacity"]).capacity.to_numpy()
            error = np.abs(raw_capacity - label[rows.cycle.to_numpy()])
            records.append(dict(cell=cell, rows=len(rows), same_to_1mAh=int((error <= .00101).sum()),
                                mean_diff_ah=float(error.mean()), max_diff_ah=float(error.max())))
    pd.DataFrame(records).to_csv(FOLDER / "development_alignment_audit.csv", index=False)


class ChargeEstimator(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(4, 24, 7, padding=3), nn.GELU(),
                                  nn.Conv1d(24, 24, 5, padding=2), nn.GELU(),
                                  nn.AvgPool1d(4), nn.Conv1d(24, 24, 5, padding=2), nn.GELU())
        self.attention = nn.MultiheadAttention(24, 3, batch_first=True) if attention else None
        self.correction = nn.Sequential(nn.Linear(104, 48), nn.GELU(), nn.Dropout(.05),
                                        nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, signal, stats, anchor):
        code = self.conv(signal)
        if self.attention is not None:
            tokens = code.transpose(1, 2)
            code = code + self.attention(tokens, tokens, tokens, need_weights=False)[0].transpose(1, 2)
        pooled = F.adaptive_avg_pool1d(code, 4).flatten(1)
        return anchor + .12 * torch.tanh(self.correction(torch.cat((pooled, stats), dim=1)).flatten())


def fit(train, sample, test_sample, kind, seed, device):
    torch.manual_seed(seed)
    trace, summary = sample
    held_trace, held_summary = test_sample
    keep = scoreable(train)
    summary_center = summary[keep].mean(axis=0)
    summary_scale = summary[keep].std(axis=0).clip(min=1e-5)
    means = np.array([3.8, 2., 1., 4.], dtype=np.float32)[None, :, None]
    scales = np.array([.4, 2., 1., 4.], dtype=np.float32)[None, :, None]

    def tensors(signal, stats):
        arrays = ((signal - means) / scales, np.clip((stats-summary_center) / summary_scale, -8, 8), stats[:, 0]/2)
        return tuple(torch.as_tensor(value, device=device) for value in arrays)

    x = tensors(trace[keep], summary[keep])
    z = tensors(held_trace, held_summary)
    y = torch.as_tensor(train.target.to_numpy(np.float32)[keep], device=device)
    counts = train.loc[keep].groupby("cell").cycle.transform("size").to_numpy(dtype=np.float32)
    weights = torch.as_tensor(counts.mean() / counts, device=device)
    model = ChargeEstimator(kind == "ChargeAttention").to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, SNAPSHOTS[-1], eta_min=.00015)
    snapshots = {}
    for epoch in range(1, SNAPSHOTS[-1] + 1):
        model.train()
        for ids in torch.randperm(len(y), device=device).split(192):
            pred = model(*(v[ids] for v in x))
            relative_error = (pred - y[ids]) / y[ids]
            loss = (weights[ids] * F.smooth_l1_loss(relative_error, torch.zeros_like(relative_error),
                                                   beta=.003, reduction="none")).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        scheduler.step()
        if epoch in SNAPSHOTS:
            model.eval()
            with torch.inference_mode():
                snapshots[str(epoch)] = torch.cat([model(*v) for v in zip(*(w.split(512) for w in z))]).cpu().numpy()
    snapshots["mean"] = np.mean(list(snapshots.values()), axis=0)
    return snapshots


def split_samples(cohort):
    cached = FOLDER / "charge_alignment.csv"
    if not cached.is_file():
        raise FileNotFoundError("Prepare charge-only features first")
    with np.load(ARTIFACT, allow_pickle=False) as source:
        held, _, _ = dataset(LABEL, test=True)
        frame = pd.concat([cohort.frame, held], ignore_index=True)
        np.testing.assert_array_equal(source["cell"], frame.cell.to_numpy(dtype=str))
        np.testing.assert_array_equal(source["cycle"], frame.cycle)
        columns = (source["trace"], source["summary"])
    count = len(cohort.frame)
    return tuple(x[:count] for x in columns), tuple(x[count:] for x in columns)


def learn_oof(cohort, train, device):
    frame = cohort.frame
    assignment = frame.cell.map(cohort.folds).to_numpy()
    results = {f"{model}:{ep}": np.full(len(frame), np.nan) for model in ARCHITECTURES
               for ep in (*map(str, SNAPSHOTS), "mean")}
    for fold in (1, 2, 3):
        keep = assignment != fold
        rows = frame.loc[keep].reset_index(drop=True)
        assert set(rows.cell).isdisjoint(frame.loc[~keep, "cell"])
        for model in ARCHITECTURES:
            parts = [fit(rows, tuple(x[keep] for x in train), tuple(x[~keep] for x in train), model, seed, device)
                     for seed in SEEDS]
            for key in parts[0]:
                results[f"{model}:{key}"][~keep] = np.mean([x[key] for x in parts], axis=0)
        print(f"Charge-curve neural validation fold {fold}/3", flush=True)
    save_oof(FOLDER / "charge_oof.npz", frame, cohort.folds, results)


def select(cohort, train):
    frame = cohort.frame
    keep = scoreable(frame)
    with np.load(FOLDER / "charge_oof.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["cell"], frame.cell.to_numpy(dtype=str))
        np.testing.assert_array_equal(data["cycle"], frame.cycle)
        np.testing.assert_array_equal(data["fold"], frame.cell.map(cohort.folds))
        forecasts = {name: data[name] for name in data.files if ":" in name}
    variants = {(name, policy): smooth(frame, pred, policy)[keep] for name, pred in forecasts.items() for policy in POLICIES}
    variants["CoulombCount", "none"] = train[1][keep, 0] / 2
    check = Validation(frame.loc[keep].reset_index(drop=True), cohort.folds, variants)
    cost, rmse, mape, worst = check.costs(np.eye(len(variants)), 1)
    options = [dict(name=key[0], policy=key[1], cost=float(cost[i]), rmse=float(rmse[i]), mape=float(mape[i]),
                    worst_fold_ratio=float(worst[i])) for i, key in enumerate(variants)]
    table = pd.DataFrame(options).sort_values("cost")
    table.to_csv(FOLDER / "validation.csv", index=False)
    choices = {model: next(r for r in table.to_dict("records") if r["name"].startswith(model + ":")) for model in ARCHITECTURES}
    winner = min(choices, key=lambda model: choices[model]["cost"])
    recipes = [dict(recipe=name, weights_pct={name: 100}) for name in ("CoulombCount", *ARCHITECTURES)]
    recipes.append(dict(recipe="selected_neural", weights_pct={winner: 100}))
    lock = dict(choices=choices, winner=winner, seeds=list(SEEDS), folds=cohort.folds, subsets=recipes,
                alignment_sha256=hashlib.sha256((FOLDER / "charge_alignment.csv").read_bytes()).hexdigest())
    write_json(FOLDER / "selection.json", lock)


def test(cohort, train, evaluation, device):
    path = FOLDER / "selection.json"
    payload = path.read_bytes()
    lock = json.loads(payload)
    assert cohort.folds == lock["folds"]
    assert hashlib.sha256((FOLDER / "charge_alignment.csv").read_bytes()).hexdigest() == lock["alignment_sha256"]
    held, _, paths = dataset(LABEL, test=True)
    assert set(held.cell).isdisjoint(cohort.frame.cell)
    guesses = {"CoulombCount": evaluation[1][:, 0] / 2}
    for model, settings in lock["choices"].items():
        _, snapshot = settings["name"].split(":")
        forecasts = [fit(cohort.frame, train, evaluation, model, seed, device)[snapshot] for seed in lock["seeds"]]
        guesses[model] = smooth(held, np.mean(forecasts, axis=0), settings["policy"])
    evaluate_forecasts(LABEL, tuple(guesses), payload, held, guesses, paths, FOLDER)
    pd.read_csv(FOLDER / "all_subset_metrics.csv").to_csv(FOLDER / "comparison.csv", index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--stage", choices=("prepare", "audit", "train", "test"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    FOLDER.mkdir(parents=True, exist_ok=True)
    cohort = data_for([LABEL])[LABEL]
    if args.stage in {"prepare", "audit"}:
        if args.archive is None:
            parser.error("--archive is required when preparing or auditing charge curves")
        (prepare if args.stage == "prepare" else audit_alignment)(args.archive, cohort)
        return
    train, held = split_samples(cohort)
    device = torch.device("cuda")
    with threadpool_limits(limits=2):
        if args.stage == "train":
            learn_oof(cohort, train, device)
            select(cohort, train)
        else:
            test(cohort, train, held, device)


if __name__ == "__main__":
    main()
