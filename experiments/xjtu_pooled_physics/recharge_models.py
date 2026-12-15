"""Train pooled ReCharge physical models and their ablations on the strict online XJTU split."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from benchmarks.peng_charge_articles import BETA, fit as fit_gru
from experiments.xjtu_pooled.protocol import GROUPS, KEY, NOMINAL_AH, Protocol, flatten
from soh.causal_capacity import CANDIDATES, charge_views, fit_candidate
from soh.peng import exposure, neural_exposure
from soh.peng.data import cell_rows, source_bounds, targets, training_context


OUTPUT = Path(__file__).parent / "results"
MAX_EPOCHS = 200
GRU = {"sc_pinn_gru": "gru_direction", "gru_no_physics": "gru"}


def tagged_cells(protocol, cells):
    out = []
    for c in cells:
        tag = np.array([group == protocol.group_of[c.cell_id] for group in GROUPS])
        out.append(replace(c, X=np.column_stack([c.X, np.broadcast_to(tag, (len(c.X), len(tag)))])))
    return out


def inner_split(protocol, source, seed):
    rng = np.random.default_rng(seed)
    held = set()
    for group in GROUPS:
        names = sorted(c.cell_id for c in source if protocol.group_of[c.cell_id] == group)
        if len(names) < 2:
            raise ValueError(f"Too few batteries in training regime {group}")
        held.update(rng.choice(names, size=max(1, round(len(names) / 5)), replace=False))
    return ([c for c in source if c.cell_id not in held], [c for c in source if c.cell_id in held])


def radial_design(source, query):
    bounds = source_bounds(source)
    x = charge_views(source, *bounds)["trend"]
    q = charge_views(query, *bounds)["trend"]
    cells, rows = cell_rows(source)
    return x, q, cells, rows


def radial(design, selected, y, seed, rbf_centres=240, *, families=("pi_rbf_trend", "rbf_trend")):
    x, query, cells, rows = design
    inputs = x[selected], y[selected], cells[selected], rows[selected]
    forecasts = {}
    for family in CANDIDATES:
        if family.name in families:
            est = fit_candidate(replace(family, rbf_centres=rbf_centres), *inputs, seed)
            forecasts[family.name] = est.predict(query)
    return forecasts


def damage(source, query, y, selected, train_idx, stop_idx, seed, *, n_regimes=exposure.REGIMES,
           hidden=neural_exposure.HIDDEN):
    ids, _ = cell_rows(source)
    sensors = np.concatenate([c.X for c in source])
    inner_regimes = exposure.fit_regimes(sensors[train_idx], seed, n_regimes)
    inner_data = neural_exposure.fingerprint_design(source, inner_regimes)
    _, best, stopped = neural_exposure.train(inner_data, y, ids, train_idx, seed, MAX_EPOCHS, stop_idx,
                                             n_regimes=n_regimes, hidden=hidden)
    regimes = exposure.fit_regimes(sensors[selected], seed, n_regimes)
    full = neural_exposure.fingerprint_design(source, regimes)
    model, _, _ = neural_exposure.train(full, y, ids, selected, seed, best, n_regimes=n_regimes, hidden=hidden)
    model.eval()
    q = neural_exposure.fingerprint_design(query, regimes)
    with torch.inference_mode():
        pred = model(*neural_exposure.tensors(q)).numpy()
    coeffs = exposure.fit_coefficients(full[0][selected], y[selected], ids[selected], constrain_damage=False,
                                       n_regimes=n_regimes)
    cols = np.r_[0:1 + source[0].X.shape[1] + n_regimes, full[0].shape[1]-n_regimes:full[0].shape[1]]
    no_recovery = exposure.fit_coefficients(full[0][selected][:, cols], y[selected], ids[selected], n_regimes=n_regimes)
    forecasts = {"neural_exposure": pred, "exposure_damage": q[0] @ model.linear.cpu().numpy(),
                 "exposure_unconstrained": q[0] @ coeffs, "exposure_without_recovery": q[0][:, cols] @ no_recovery}
    return forecasts, best, stopped


def train_split(protocol, source_by_group, heldout_by_group, seed, label, audit, full_labels=False,
                *, rbf_centres=240, gru_width=32, n_regimes=exposure.REGIMES):
    source = tagged_cells(protocol, flatten(source_by_group))
    query = tagged_cells(protocol, flatten(heldout_by_group))
    ids, _ = cell_rows(source)
    qids, _ = cell_rows(query)
    if set(ids) & set(qids):
        raise ValueError("A query battery is in the training pool")
    y = targets(source, NOMINAL_AH)
    selected = (np.arange(len(y)) if full_labels else np.sort(training_context(protocol.api, y, seed)[0]))
    if set(ids[selected]) != set(ids):
        raise ValueError("A training battery is missing from the labeled context")
    inner, stop = inner_split(protocol, source, seed)
    held = {c.cell_id for c in stop}
    stop_mask = np.isin(ids, list(held))
    inner_idx, stop_idx = selected[~stop_mask[selected]], selected[stop_mask[selected]]
    stop_y = y[stop_mask]
    allowed = np.isin(np.arange(len(y)), selected)
    stop_used = allowed[stop_mask]
    stop_ids = ids[stop_mask]
    validation = []
    for c in stop:
        mask = (stop_ids == c.cell_id) & stop_used
        if not mask.any():
            raise ValueError(f"No labeled cycles for internal validation of {c.cell_id}")
        validation.append((mask, stop_y[mask]))
    shared = dict(split=label, seed=seed, training_batteries=len(set(ids)), query_batteries=len(set(qids)),
                  train_rows_available=len(ids), labeled_rows=len(selected), internal_fit_cells=len(inner),
                  internal_stop_cells=len(stop), internal_fit_rows=len(inner_idx), internal_stop_rows=len(stop_idx))
    forecasts = radial(radial_design(source, query), selected, y, seed, rbf_centres)
    physical, best, stopped = damage(source, query, y, selected, inner_idx, stop_idx, seed, n_regimes=n_regimes)
    forecasts.update(physical)
    audit.append(dict(**shared, model="neural_exposure", best_epoch=best, stop_epoch=stopped))
    for model_name, name in GRU.items():
        args = dict(context=None, api=protocol.api, nominal=NOMINAL_AH, seed=seed,
                    device="cpu", beta=BETA["XJTU"], gru_width=gru_width)
        _, epoch = fit_gru(name, inner, stop, **args, epochs=MAX_EPOCHS,
                           validation=validation, label_indices=np.flatnonzero(allowed[~stop_mask]))
        forecasts[model_name], _ = fit_gru(name, source, query, **args, epochs=epoch, label_indices=selected)
        audit.append(dict(**shared, model=model_name, best_epoch=epoch, stop_epoch=min(MAX_EPOCHS, epoch + 12)))
    if not all(np.isfinite(v).all() and len(v) == len(qids) for v in forecasts.values()):
        raise ValueError(f"Invalid forecasts: {label}/{seed}")
    print(f"{label} seed={seed}, train={len(selected)}/{len(y)}, epochs={[(r['model'], r['best_epoch']) for r in audit[-3:]]}", flush=True)
    return protocol.rows(query).set_index(KEY, verify_integrity=True).assign(**forecasts)


def run(artifacts, output, full_labels):
    protocol = Protocol(artifacts)
    output.mkdir(parents=True, exist_ok=True)
    audit, oof, tests = [], [], []
    for k in range(3):
        dev, valid = protocol.split(k)
        forecasts = train_split(protocol, dev, valid, 42, f"fold{k}", audit, full_labels)
        y = targets(flatten(valid), NOMINAL_AH)
        oof.append(forecasts.assign(fold=k, target=y))
    compression = dict(method="gzip", mtime=0)
    development = pd.concat(oof, verify_integrity=True).sort_index()
    np.testing.assert_array_equal(development.fold, development.index.get_level_values("cell").map(protocol.fold_of))
    development.to_csv(output / "recharge_validation.csv.gz", compression=compression)
    for seed in range(5):
        dev, test = protocol.split(None)
        frame = train_split(protocol, dev, test, seed, "test", audit, full_labels)
        tests.append(frame.sort_index().add_suffix(f"__s{seed}"))
    truth = protocol.rows(flatten(test)).assign(target=targets(flatten(test), NOMINAL_AH)).set_index(KEY).sort_index()
    for estimates in tests:
        pd.testing.assert_index_equal(truth.index, estimates.index)
    pd.concat([truth, *tests], axis=1, verify_integrity=True).to_csv(output / "recharge_test.csv.gz", compression=compression)
    pd.DataFrame(audit).to_csv(output / "recharge_epochs.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--full-labels", action="store_true", help="Train on all labeled cycles instead of Peng's 2048-row context")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=2):
        run(args.artifacts.resolve(), args.output, args.full_labels)
