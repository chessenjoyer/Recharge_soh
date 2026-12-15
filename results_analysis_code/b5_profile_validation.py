"""Validate the frozen XJTU B5 offline ensemble, including its residual-profile calibration."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from recharge_baseline.pikan_catboost import author_module
from soh.constants import LIU_CHECKOUT, LIU_COMMIT, LIU_SNAPSHOT, PROCESSED_RESULTS
from soh.cycle_data import verify_commit
from soh.liu.pikan_causal_blend_search import profiles, scoreable
from soh.liu.pikan_full_history import take
from soh.metrics import summarize
from soh.release.refit_liu import cohort_paths, fit_b5_calibration, fit_compact, weighted


def validate(artifacts, device):
    group = "XJTU_B5"
    repo = artifacts / LIU_CHECKOUT
    verify_commit(repo, LIU_COMMIT)
    plan = json.loads((PROCESSED_RESULTS / "final_replay/refit_protocol.json").read_bytes())["liu"][group]
    payload = (PROCESSED_RESULTS / "full_history/compact_five/XJTU_B5.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(payload).hexdigest() != plan["published_selection_sha256"]:
        raise ValueError("Frozen B5 selection changed")
    lock = json.loads(payload)
    split = json.loads((PROCESSED_RESULTS / "full_history/folds.json").read_bytes())[group]
    archived, = lock["subsets"]
    if (lock["calibration"] != "sensor_profile" or plan["weights_pct"] != archived["weights_pct"]
            or lock["folds"] != split["validation_folds"] or plan["recipe"] != archived["recipe"]):
        raise ValueError("B5 release recipe, calibration or folds differ")
    paths, test_paths, nominal = cohort_paths(group, repo)
    names = {path.relative_to(repo / "Data").as_posix() for path in paths}
    if names != set(lock["folds"]) or set(paths) & set(test_paths):
        raise ValueError("Unexpected B5 development batteries")
    frame, x = profiles(paths, nominal, with_targets=True, repo=repo)
    fold = frame.cell.map(lock["folds"])
    result = frame.assign(fold=fold, before=np.nan, prediction=np.nan)
    author = author_module(artifacts / LIU_SNAPSHOT)
    author.device = str(device)
    for which in sorted(fold.unique()):
        val = fold.eq(which).to_numpy()
        train_set = take(frame, x, ~val)
        held_set = take(frame, x, val, targets=False)
        inner = {name: index for name, index in lock["folds"].items() if index != which}
        if (len(inner) != 4 or len(set(inner.values())) != 2 or set(inner) != set(train_set[0].cell)
                or set(inner) & set(held_set[0].cell) or "target" in held_set[0]):
            raise ValueError("Invalid nested calibration split")
        # The correction uses inner-fold residuals from the four training cells only.
        bank = fit_compact(group, train_set, held_set, plan, author, None, device)
        result.loc[val, "before"] = weighted(plan["weights_pct"], bank)
        result.loc[val, "prediction"] = fit_b5_calibration(train_set, held_set, plan, inner, bank, author, None, device)
        print(f"B5 calibration fold {which} completed", flush=True)
    if result.duplicated(["cell", "cycle"]).any() or not np.isfinite(result[["before", "prediction"]]).all().all():
        raise ValueError("Incomplete B5 OOF or duplicate cycle")
    if result.prediction.sub(result.before).abs().max() > .7 * .006 + 1e-12:
        raise ValueError("Sensor-profile correction exceeds its frozen bound")
    keep = scoreable(frame)
    prior, _ = summarize(frame.cell.to_numpy()[keep], frame.target.to_numpy()[keep], result.before.to_numpy()[keep])
    np.testing.assert_allclose([prior["macro_rmse_pp"], prior["macro_mape_pct"]],
                               [archived["validation_rmse"], archived["validation_mape"]], rtol=0, atol=3e-6,
                               err_msg="Base ensemble differs from the original B5 OOF before calibration")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "selections/b5_profile_oof.csv.gz")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        result = validate(args.artifacts.resolve(), torch.device("cuda"))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    result.to_csv(args.output, index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    main()
