"""Refit the CatBoost, MLP and RBF variants chosen on the XJTU validation folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.xjtu_capacity.heldout import RESULTS, locked_recipe
from experiments.xjtu_pooled import network
from experiments.xjtu_pooled.protocol import KEY, Protocol, flatten
from experiments.xjtu_pooled_physics import filters, recharge_models
from experiments.xjtu_pooled_physics.blend import SEEDS
from soh.peng.data import training_context


def refit(artifacts, output):
    recipe = locked_recipe()
    required = {"filter_catboost": "d9", "mlp": "width64", "rbf_trend": "960centres"}
    if required != {name: variant for name, variant in recipe["variants"].items() if variant != "baseline"}:
        raise ValueError("The refit implementations do not match the validation-selected components")
    protocol = Protocol(artifacts)
    manifest = json.loads((filters.OUT / "filter_stopping_protocol.json").read_bytes())
    if manifest["batteries"] != protocol.manifest() or manifest["seeds"] != list(SEEDS):
        raise ValueError("The test battery roster or seeds differ from the original common ensemble")
    train, test = map(flatten, protocol.split(None))
    rows = protocol.rows(test).set_index(KEY, verify_integrity=True)
    estimates = []
    with threadpool_limits(limits=2):
        design = protocol.design(train, test, tagged=True)
        y = design[1]
        anchor = filters.anchor_design(*design)
        rbf_design = recharge_models.radial_design(
            recharge_models.tagged_cells(protocol, train), recharge_models.tagged_cells(protocol, test)
        )
        mlp = network.predict_seeds(*design, SEEDS, width=64)
        for seed in SEEDS:
            selected = np.sort(training_context(protocol.api, y, seed)[0])
            if len(selected) != 2048:
                raise ValueError("The published RBF context contains 2048 labeled training rows")
            rbf = recharge_models.radial(rbf_design, selected, y, seed, rbf_centres=960, families=("rbf_trend",))
            tree = filters.fit_anchor(*anchor, seed, depth=9)
            frame = rows.assign(mlp=mlp[seed], filter_catboost=tree, **rbf)
            estimates.append(frame.add_suffix(f"__s{seed}"))
            print(f"Finished held-out predictions for seed {seed}", flush=True)
    table = pd.concat(estimates, axis=1, verify_integrity=True).sort_index()
    if (table.shape != (5587, 15) or table.index.get_level_values("cell").nunique() != 13
            or not np.isfinite(table.to_numpy()).all()):
        raise ValueError("Expected 5587 cycles from 13 cells, for three models and five seeds")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "selected_components_test.csv.gz"
    temporary = path.with_suffix(".tmp")
    table.to_csv(temporary, compression={"method": "gzip", "mtime": 0})
    temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS, help="Directory for the test component predictions")
    args = parser.parse_args()
    refit(args.artifacts, args.output)
