"""Compare input availability with the model and held-out batteries fixed."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.architecture_search import assemble
from soh.metrics import summarize
from soh.constants import (
    BENCHMARK_THREADS,
    DEFAULT_SEED,
    LIU_CHECKOUT,
    LIU_COMMIT,
    PROJECT_ROOT,
    SOH_ARCHITECTURES,
    SOH_MODES,
    TABLE71_BLENDS_NAMES,
)
from soh.cycle_data import InputScaler, cohort_files, read_sensors, targets, verify_commit
from soh.soh_models import fit_model


def compare_group(source, group):
    train, test, nominal = cohort_files(group, source)
    train_frames = [read_sensors(path) for path in train]
    train_cells = np.repeat([path.stem for path in train], [len(frame) for frame in train_frames])
    train_y = targets(train, nominal)
    config = next(candidate for candidate in SOH_ARCHITECTURES if candidate.family == "histgb")
    train_x = {mode: assemble(train_frames, mode, "raw") for mode in SOH_MODES}
    scalers = {mode: InputScaler.fit(values, mode) for mode, values in train_x.items()}
    train_x = {mode: scalers[mode].transform(values) for mode, values in train_x.items()}
    # Swap only the last column (age); the other 16 columns keep their sensor protocol.
    models = {}
    for sensors in SOH_MODES:
        for age in SOH_MODES:
            design = np.column_stack((train_x[sensors][:, :-1], train_x[age][:, -1]))
            models[sensors, age] = fit_model(config, design, train_y, train_cells, epochs=1,
                                            seed=DEFAULT_SEED, device=None, kan=None)

    test_frames = [read_sensors(path) for path in test]
    test_cells = np.repeat([path.relative_to(source / "Data").as_posix() for path in test],
                           [len(frame) for frame in test_frames])
    test_x = {mode: scalers[mode].transform(assemble(test_frames, mode, "raw")) for mode in SOH_MODES}
    predictions = {key: model.predict(np.column_stack((test_x[key[0]][:, :-1], test_x[key[1]][:, -1])))
                   for key, model in models.items()}
    truth = targets(test, nominal)
    rows, details = [], []
    for (sensors, age), estimate in predictions.items():
        metrics, by_cell = summarize(test_cells, truth, estimate)
        labels = dict(group=group, sensor_protocol=sensors, age_protocol=age)
        rows.append(dict(**labels, test_cells=len(test), **metrics))
        details.append(by_cell.assign(**labels))
    return rows, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--groups", nargs="+", choices=TABLE71_BLENDS_NAMES, default=TABLE71_BLENDS_NAMES)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    source = args.workspace.resolve() / "artifacts" / LIU_CHECKOUT
    verify_commit(source, LIU_COMMIT)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, details = [], []
    with threadpool_limits(limits=BENCHMARK_THREADS):
        for group in dict.fromkeys(args.groups):
            group_rows, group_details = compare_group(source, group)
            rows.extend(group_rows)
            details.extend(group_details)
            print(f"{group}: {group_rows[0]['scored_rows']} shared test rows", flush=True)
    pd.DataFrame(rows).to_csv(args.output / "modes.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(args.output / "modes_by_cell.csv", index=False)


if __name__ == "__main__":
    main()
