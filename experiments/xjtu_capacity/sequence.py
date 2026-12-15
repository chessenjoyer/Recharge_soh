"""Vary model capacity and labeled cycles independently on pooled XJTU development folds."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import KEY, NOMINAL_AH, Protocol, flatten
from experiments.xjtu_pooled_physics import pi_transformer, recharge_models
from soh.peng.data import cell_rows, targets, training_context


OUT = Path(__file__).parent / "results"
SEED = 42
FAMILIES = ("recharge", "transformer", "damage_hidden", "radial")
VARIANTS = ("wide", "full", "extra")


def tagged_context(protocol, source, query, seed):
    train = recharge_models.tagged_cells(protocol, flatten(source))
    external = recharge_models.tagged_cells(protocol, flatten(query))
    cells, _ = cell_rows(train)
    if set(cells) & {c.cell_id for c in external}:
        raise ValueError("Held-out battery in training pool")
    y = targets(train, NOMINAL_AH)
    indices = np.sort(training_context(protocol.api, y, seed)[0])
    return train, external, cells, y, indices


def extra_damage_width(protocol, source, query, seed):
    train, external, cells, y, indices = tagged_context(protocol, source, query, seed)
    _, stop = recharge_models.inner_split(protocol, train, seed)
    stopping = np.isin(cells[indices], [c.cell_id for c in stop])
    forecasts, best, last = recharge_models.damage(
        train, external, y, indices, indices[~stopping], indices[stopping], seed, hidden=24,
    )
    info = dict(model="neural_exposure", best_epoch=best, stop_epoch=last, labeled_rows=len(indices))
    return protocol.rows(external).set_index(KEY).assign(neural_exposure=forecasts["neural_exposure"]), info


def fold_predictions(protocol, family, variant, fold):
    source, query = protocol.split(fold)
    wide = variant == "wide"
    audit = []
    if family == "recharge":
        prediction = recharge_models.train_split(
            protocol, source, query, SEED, f"fold{fold}", audit, full_labels=not wide,
            rbf_centres=480 if wide else 240, gru_width=64 if wide else 32, n_regimes=16 if wide else 8,
        )
    elif family == "transformer":
        width = {"wide": 48, "full": 24, "extra": 72}[variant]
        prediction = pi_transformer.train_split(
            protocol, source, query, SEED, f"fold{fold}", audit, full_labels=variant == "full", width=width,
        )
    elif family == "radial":
        train, external, _, y, selected = tagged_context(protocol, source, query, SEED)
        design = recharge_models.radial_design(train, external)
        forecasts = recharge_models.radial(design, selected, y, SEED, rbf_centres=960)
        prediction = protocol.rows(external).set_index(KEY).assign(**forecasts)
        audit.extend(dict(model=name, seed=SEED, labeled_rows=len(selected), centres=960) for name in forecasts)
    else:
        prediction, record = extra_damage_width(protocol, source, query, SEED)
        audit.append(record)
    names = {("damage_hidden", "wide"): "hidden24", ("radial", "extra"): "960centres",
             ("transformer", "extra"): "width72"}
    variant_name = names.get((family, variant), variant)
    expected = protocol.rows(flatten(query)).set_index(KEY).sort_index()
    prediction = prediction.add_suffix("__" + variant_name).sort_index()
    pd.testing.assert_index_equal(prediction.index, expected.index)
    if not np.isfinite(prediction).all().all():
        raise ValueError("Non-finite development predictions")
    return prediction, pd.DataFrame(audit).assign(fold=fold, variant=variant_name)


def combinations():
    return [("recharge", "wide"), ("recharge", "full"), ("transformer", "wide"), ("transformer", "full"),
            ("damage_hidden", "wide"), ("radial", "extra"), ("transformer", "extra")]


def collect(protocol, output, cache):
    expected = protocol.rows(flatten(protocol.development)).set_index(KEY).sort_index()
    fold_by_cell = expected.index.get_level_values("cell").map(protocol.fold_of)
    all_predictions, all_epochs = [], []
    for family, variant in combinations():
        parts = []
        for fold in range(3):
            path = cache / f"{family}_{variant}_{fold}"
            part = pd.read_csv(str(path) + ".csv.gz").set_index(KEY, verify_integrity=True).sort_index()
            pd.testing.assert_index_equal(part.index, expected.index[fold_by_cell == fold])
            parts.append(part)
            all_epochs.append(pd.read_csv(str(path) + "_epochs.csv"))
        block = pd.concat(parts, verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(block.index, expected.index)
        all_predictions.append(block)
    result = pd.concat(all_predictions, axis=1, verify_integrity=True)
    if result.shape != (17559, 25) or not np.isfinite(result).all().all():
        raise ValueError("Incomplete capacity experiment")
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "sequence_validation.csv.gz", compression={"method": "gzip", "mtime": 0})
    pd.concat(all_epochs, ignore_index=True).to_csv(output / "sequence_epochs.csv", index=False)
    print(f"Verified {result.shape[0]} development cycles, {result.shape[1]} forecast variants.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--work", type=Path, required=True, help="Scratch directory for intermediate fold predictions")
    parser.add_argument("--family", choices=FAMILIES, help="Restrict training to one family")
    parser.add_argument("--variant", choices=VARIANTS, help="Restrict training to one experiment setting")
    parser.add_argument("--fold", type=int, choices=range(3), help="Restrict training to one fold")
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    protocol = Protocol(args.artifacts.resolve())
    args.work.mkdir(parents=True, exist_ok=True)
    if not args.collect_only:
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        folds = range(3) if args.fold is None else [args.fold]
        with threadpool_limits(2):
            for family, variant in combinations():
                if (args.family and family != args.family) or (args.variant and variant != args.variant):
                    continue
                for fold in folds:
                    print(f"Training {family} {variant} fold {fold}", flush=True)
                    start = monotonic()
                    pred, audit = fold_predictions(protocol, family, variant, fold)
                    print(f"Fit and prediction took {monotonic() - start:.1f} s", flush=True)
                    dest = args.work / f"{family}_{variant}_{fold}"
                    pred.to_csv(str(dest) + ".csv.gz", compression={"method": "gzip", "mtime": 0})
                    audit.to_csv(str(dest) + "_epochs.csv", index=False)
    if args.collect_only or not any((args.family, args.variant, args.fold is not None)):
        collect(protocol, args.output, args.work)


if __name__ == "__main__":
    main()
