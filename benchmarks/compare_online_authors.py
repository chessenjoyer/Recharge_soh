"""Compare refitted author networks and the cell-bagged online ensemble on shared test cycles."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from soh.metrics import summarize
from soh.constants import LIU_COHORTS, TABLE71_BLENDS_NAMES

ONLINE_MODEL = "new_cell_bagged"
TEST_KEY = ["seed", "cell", "original_row"]


def unit_name(label, dataset, group, i):
    if dataset == "XJTU":
        return f"XJTU-{group}"
    if dataset == "TJU":
        return f"TJU-{i+1}"
    return label


def online_test(peng_folder, tabm_folder):
    """Check all Peng and TabM test rows before restricting the comparison to shared cycles."""
    frames = []
    for folder, models in ((peng_folder, []), (tabm_folder, [ONLINE_MODEL])):
        frame = pd.read_csv(folder / "test_predictions.csv.gz", usecols=[*TEST_KEY, "target", *models],
                            float_precision="round_trip")
        if frame[TEST_KEY].isna().any().any() or not np.isfinite(frame[["target", *models]]).all().all():
            raise ValueError(f"{folder.name}: missing test key or non-finite value")
        frames.append(frame.set_index(TEST_KEY, verify_integrity=True).sort_index())
    reference, final = frames
    if not final.index.equals(reference.index):
        raise ValueError(f"{tabm_folder.name}: Peng and TabM test keys differ")
    if not np.array_equal(final.target, reference.target):
        raise ValueError(f"{tabm_folder.name}: Peng and TabM test targets differ")
    if sorted(final.index.unique("seed")) != list(range(5)):
        raise ValueError(f"{tabm_folder.name}: expected context seeds 0 through 4")
    first = final.xs(0, level="seed").target
    for seed in range(1, 5):
        if not first.equals(final.xs(seed, level="seed").target):
            raise ValueError(f"{tabm_folder.name}: different cycles or target in context {seed}")
    return final.reset_index().rename(columns={"original_row": "cycle"})


def peng_cell_paths(selection, author_paths, tju_directory=None):
    """Match Peng cell names to relative paths in the authors' dataset."""
    paths = {}
    for value in author_paths:
        path = Path(value)
        if tju_directory is not None and path.parent.name != tju_directory:
            continue
        if path.stem in paths and paths[path.stem] != value:
            raise ValueError(f"Ambiguous Peng cell {path.stem} within the selected dataset folder")
        paths[path.stem] = value
    source = {c for fold in selection["folds"] for c in fold["valid"]}
    for fold in selection["folds"]:
        if set(fold["source"]) != source - set(fold["valid"]):
            raise ValueError("Peng fold uses an inconsistent development roster")
    names = source | set(selection["test_cells"])
    if missing := names - paths.keys():
        raise ValueError(f"No author path for Peng cells {sorted(missing)}")
    return {name: paths[name] for name in names}, {paths[name] for name in source}


def compare(author_folder, peng_folder, tabm_folder, label, online, plan, tju_directory=None):
    net = json.loads((author_folder / "protocol.json").read_bytes())
    selection = json.loads((peng_folder / "selection.json").read_bytes())
    offline = pd.read_csv(author_folder / "predictions.csv.gz")
    keys = ["cell", "cycle"]
    left = offline.set_index(keys, verify_integrity=True)
    seeds = sorted(online.seed.unique())
    dev_a, test_a = set(net["development_cells"]), set(net["test_cells"])
    if set(offline.cell) != test_a or set(online.cell) != set(selection["test_cells"]):
        raise ValueError(f"{label}: prediction IDs do not match the declared test roster")
    paths, dev_b = peng_cell_paths(selection, dev_a | test_a, tju_directory)
    online = online.assign(cell=online.cell.map(paths))
    cells_a, cells_b = set(offline.cell), set(online.cell)
    overlap = cells_a & cells_b
    contaminated = (cells_a & dev_a) | (cells_b & dev_b)
    online_test_in_author_dev, author_test_in_online_dev = cells_b & dev_a, cells_a & dev_b
    reasons = []
    if cells_a != cells_b:
        reasons.append("different_full_test_rosters")
    if contaminated:
        reasons.append("test_cell_in_own_development")
    if online_test_in_author_dev or author_test_in_online_dev:
        reasons.append("opposite_test_cells_used_for_development")
    weights = plan["cell_bagged"]
    record = dict(author=net["author"], group=label, online_unit=peng_folder.name, online_model=ONLINE_MODEL,
                  online_prediction_source=f"{tabm_folder.parent.name}/{tabm_folder.name}/test_predictions.csv.gz",
                  online_key_reference=f"{peng_folder.parent.name}/{peng_folder.name}/test_predictions.csv.gz",
                  online_folds_source=f"{peng_folder.parent.name}/{peng_folder.name}/selection.json",
                  online_weights_source=f"{tabm_folder.parent.name}/selection.json",
                  online_weights=json.dumps(weights, sort_keys=True), online_includes_tabm=plan["tabm"] in weights,
                  cell_identity="dataset_relative_csv_path", author_development_cells=len(dev_a),
                  online_development_cells=len(dev_b), author_test_cells=len(cells_a), online_test_cells=len(cells_b),
                  shared_development_cells=len(dev_a & dev_b), test_cells_in_development=len(contaminated),
                  online_test_cells_in_author_development=len(online_test_in_author_dev),
                  author_test_cells_in_online_development=len(author_test_in_online_dev),
                  affected_test_cells=json.dumps(sorted(contaminated)),
                  author_commit=net["commit"], author_device=net["device"],
                  author_seed=net["seed"], online_seeds=len(seeds), same_development_cells=(dev_a == dev_b),
                  same_test_cells=(cells_a == cells_b), author_fit_group=net["group"], shared_cells=len(overlap),
                  author_rows_on_shared_cells=int(offline.cell.isin(overlap).sum()),
                  online_rows=int((online.seed == seeds[0]).sum()))
    labels = None
    scores = []
    for seed, frame in online.groupby("seed"):
        right = frame.set_index(keys, verify_integrity=True)
        joined = left.join(right[["target", ONLINE_MODEL]], how="inner", rsuffix="_online").sort_index()
        if not np.isfinite(joined[["target", "target_online", "prediction", ONLINE_MODEL]]).all().all():
            raise ValueError(f"{label}: non-finite author/online comparison")
        if labels is None:
            labels = joined.target_online
            delta = (joined.target - joined.target_online).abs()
            record.update(shared_rows=len(joined), target_mismatches=int(delta.gt(2.5e-7).sum()),
                          max_abs_target_difference=float(delta.max()))
            if not len(joined):
                reasons.append("no_common_cycles")
            if record["target_mismatches"]:
                reasons.append("different_soh_targets")
        elif not labels.equals(joined.target_online):
            raise ValueError(f"{label}: different common cycles or target for seed {seed}")
        if reasons:
            continue
        cells = joined.index.get_level_values("cell").to_numpy()
        for name, key in (("author", "prediction"), ("online", ONLINE_MODEL)):
            metric, _ = summarize(cells, joined.target.to_numpy(), joined[key].to_numpy())
            scores.append(dict(model=name, seed=seed, **metric))
    record["scored"] = bool(scores)
    record["exclusion_reason"] = ";".join(reasons)
    if scores:
        medians = pd.DataFrame(scores).groupby("model")[["macro_rmse_pp", "macro_mape_pct"]].median()
        for model, row in medians.iterrows():
            record[f"{model}_rmse_pp"], record[f"{model}_mape_pct"] = row
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("peng", "tabm", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("liu", "wang", "pgkan"):
        p.add_argument("--" + name, type=Path, nargs="+", required=True,
                       help="Author directories or explicit metrics.json files for the selected refits")
    p.add_argument("--groups", nargs="+", choices=TABLE71_BLENDS_NAMES,
                   help="Compare selected groups only (default: all eleven)")
    args = p.parse_args()
    plans = {row["unit"]: row for row in json.loads((args.tabm / "selection.json").read_bytes())}
    records = []
    for label, (dataset, batch, group, _) in zip(TABLE71_BLENDS_NAMES, LIU_COHORTS, strict=True):
        if args.groups and label not in args.groups:
            continue
        unit = unit_name(label, dataset, group, batch)
        peng_folder, tabm_folder = args.peng / unit, args.tabm / unit
        online = online_test(peng_folder, tabm_folder)
        for author in ("liu", "wang", "pgkan"):
            relative = Path(dataset if author == "pgkan" else label) / "seed_42"
            candidates = []
            for path in getattr(args, author):
                metrics = path if path.name == "metrics.json" else path / relative / "metrics.json"
                if metrics.is_file() and metrics.parent.parts[-2:] == relative.parts:
                    candidates.append(metrics.parent)
            if len(candidates) != 1:
                raise ValueError(f"{author}/{relative}: expected one completed author fit, found {len(candidates)}")
            folder = candidates[0]
            records.append(compare(folder, peng_folder, tabm_folder, label, online, plans[unit],
                                   group if dataset == "TJU" else None))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
