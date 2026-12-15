"""Published Zhao holdouts and the matching ReCharge battery-level validation folds."""

import json

from soh.constants import AUTHOR_REFIT_COMMITS, DEFAULT_SEED


def protocol(sources, dataset, *, require_scores=False):
    """Locate one saved run and verify the author revision, group and seed."""
    trials = [folder / "pgkan" / dataset / f"seed_{DEFAULT_SEED}" for folder in sources]
    matches = [folder for folder in trials if (folder / "protocol.json").is_file()
               and (not require_scores or (folder / "metrics.json").is_file())]
    if len(matches) != 1:
        raise ValueError(f"Expected one PGKAN {dataset} protocol, found {len(matches)}")
    path = matches[0]
    data = json.loads((path / "protocol.json").read_bytes())
    if (data["author"], data["commit"], data["group"], data["seed"]) != (
        "pgkan", AUTHOR_REFIT_COMMITS["pgkan"], dataset, DEFAULT_SEED,
    ):
        raise ValueError(f"Wrong PGKAN protocol: {path}")
    return path, data


def online_split(artifacts, group):
    """Load development/test IDs, rated capacity and the frozen model selection."""
    _, meta = protocol(artifacts.glob("full_20261201*"), group, require_scores=True)
    # MIT/HUST share Liu's split. Pooled XJTU/TJU have their own fitted model directories.
    run = "full_20261201_pgkan_online_cpu" if group in ("XJTU", "TJU") else "soh_matched_modes_full_dec01"
    selection = json.loads((artifacts / run / group / "online/selection.json").read_bytes())
    train, test = meta["development_cells"], meta["test_cells"]
    folds = selection["validation_folds"]
    val = [cell for f in folds for cell in f["validation_cells"]]
    if (set(train) & set(test) or sorted(val) != sorted(train) or set(selection["test_cells"]) != set(test)
            or any(set(f["train_cells"]) != set(train) - set(f["validation_cells"]) for f in folds)):
        raise ValueError(f"Different or overlapping battery split: {group}")
    return train, test, meta["test_nominal_capacity"], selection
