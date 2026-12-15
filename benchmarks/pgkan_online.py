"""Fit and compare one online ensemble on each PGKAN split, including pooled TJU."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.architecture_search import run_group
from soh.metrics import summarize
from soh.constants import (
    AUTHOR_REFIT_COMMITS, DEFAULT_SEED, LIU_COHORTS, LIU_COMMIT, PGKAN_DATASETS, SOH_ARCHITECTURES,
)
from soh.cycle_data import verify_commit
from soh.pgkan_protocol import protocol
from soh.soh_models import pinned_kan


def fit(cli):
    verify_commit(cli.source, LIU_COMMIT)
    kan = pinned_kan(cli.source)
    args = SimpleNamespace(mode="online", features="history", blend=True, seeds=[DEFAULT_SEED], epochs=cli.epochs,
                           tabpfn_checkpoint=None, audit_only=False, skip_test=False)
    cli.run.mkdir(parents=True, exist_ok=False)
    meta = dict(device=cli.device, epochs=cli.epochs, seed=DEFAULT_SEED, groups=cli.groups,
                source_commit=LIU_COMMIT, author_commit=AUTHOR_REFIT_COMMITS["pgkan"],
                candidates=[c.name for c in SOH_ARCHITECTURES], features=args.features, mode=args.mode)
    (cli.run / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    torch.set_num_threads(1)
    for group in cli.groups:
        _, data = protocol(cli.originals, group)
        cohort = []
        for part in ("development_cells", "test_cells"):
            names = data[part]
            paths = [(cli.source / "Data" / name).resolve(strict=True) for name in names]
            if len(set(paths)) != len(paths) or any(not path.is_relative_to(cli.source / "Data") for path in paths):
                raise ValueError(f"Unexpected battery IDs in {group}")
            cohort.append(paths)
        # PGKAN's merged TJU loader applies the nominal rating of the first training batch to all cells.
        train_batch = Path(data["development_cells"][0]).parts[1]
        ratings = {rating for dataset, _, batch, rating in LIU_COHORTS
                   if dataset == group and (group != "TJU" or train_batch == batch)}
        if len(ratings) != 1:
            raise ValueError(f"Unknown development nominal capacity for {group}")
        rating = ratings.pop()
        if data.get("development_nominal_capacity", rating) != rating or data["test_nominal_capacity"] != rating:
            raise ValueError(f"Inconsistent capacity definition for {group}")
        cohort.append(rating)
        with threadpool_limits(limits=1):
            _, audit = run_group(group, cli.source, cli.run, args, SOH_ARCHITECTURES, torch.device(cli.device), kan,
                                 cohort=cohort)
        pd.DataFrame(audit).to_csv(cli.run / group / "prefix_audit.csv", index=False)


def report(cli):
    records = []
    for group in cli.groups:
        origin, data = protocol(cli.originals, group, require_scores=True)
        directory = (cli.run if (cli.run / group / "online/selection.json").is_file() else cli.shared_run)
        if directory is None:
            raise ValueError(f"Missing ReCharge run for {group}")
        folder = directory / group / "online"
        settings = json.loads((folder / "selection.json").read_bytes())
        if (settings["source_commit"], settings["mode"], settings["feature_set"]) != (LIU_COMMIT, "online", "history"):
            raise ValueError(f"Wrong ReCharge protocol at {folder}")
        development, tested = set(data["development_cells"]), set(data["test_cells"])
        folds = settings["validation_folds"]
        validation = [cell for fold in folds for cell in fold["validation_cells"]]
        if (set(settings["test_cells"]) != tested or set(validation) != development or len(validation) != len(development)
                or any(set(f["train_cells"]) != development - set(f["validation_cells"]) for f in folds)):
            raise ValueError(f"Train or test membership differs: {group}")
        author = pd.read_csv(origin / "predictions.csv.gz", dtype={"target": np.float32, "prediction": np.float32})
        online = pd.read_csv(folder / "blend_test_predictions.csv", dtype={"target": np.float32})
        paired = author.merge(online, on=["cell", "cycle"], how="left", suffixes=("_author", "_online"),
                              validate="one_to_one", indicator=True)
        if set(online.cell) != tested or len(paired) != data["test_pairs"] or not paired._merge.eq("both").all():
            raise ValueError(f"Missing held-out cycles: {group}")
        np.testing.assert_allclose(paired.target_author, paired.target_online, atol=2.5e-7, rtol=0)
        record = dict(group=group, seed=settings["refit_seed"], epochs=settings["training_epochs"],
                      dev_cells=len(development), test_cells=len(tested), target_nominal_ah=data["test_nominal_capacity"],
                      matched_cycles=len(paired), all_csv_cycles=len(online),
                      source_validation_objective=settings["blend"]["validation_objective"],
                      weights=json.dumps({m: s["weight"] for m, s in settings["blend"]["members"].items()}))
        for key in ("author", "online"):
            metrics, _ = summarize(paired.cell, paired.target_author, paired["prediction_" + key])
            record.update({key + "_rmse_pp": metrics["macro_rmse_pp"], key + "_mape_pct": metrics["macro_mape_pct"]})
        full, _ = summarize(online.cell, online.target, online.prediction)
        record.update(all_valid_csv_cycles=full["scored_rows"], all_cycle_online_rmse_pp=full["macro_rmse_pp"],
                      all_cycle_online_mape_pct=full["macro_mape_pct"])
        for metric in ("rmse_pp", "mape_pct"):
            record["gain_" + metric.split("_")[0] + "_pct"] = 100*(1-record["online_"+metric]/record["author_"+metric])
        records.append(record)
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(cli.output, index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("fit", "report"))
    p.add_argument("--source", type=Path, help="Pinned Liu checkout sharing all PGKAN CSV blobs")
    p.add_argument("--originals", nargs="+", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--groups", nargs="+", choices=PGKAN_DATASETS)
    p.add_argument("--shared-run", type=Path, help="Already fully trained online Liu MIT and HUST, with identical splits")
    p.add_argument("--output", type=Path, help="Result CSV for report")
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    cli = p.parse_args()
    cli.groups = cli.groups or (["XJTU", "TJU"] if cli.step == "fit" else PGKAN_DATASETS)
    if len(set(cli.groups)) != len(cli.groups):
        p.error("Use each group once")
    if cli.step == "fit":
        if cli.source is None or cli.epochs < 1 or (cli.device == "cuda" and not torch.cuda.is_available()):
            p.error("fit requires a source checkout, positive epochs and an available device")
        cli.source = cli.source.resolve()
        fit(cli)
    elif cli.output is None:
        p.error("report requires --output")
    else:
        report(cli)


if __name__ == "__main__":
    main()
