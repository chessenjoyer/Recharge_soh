"""Select a single estimator on development batteries and score the fixed Liu/Wang test."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.wang_archive import scores as wang_scores
from soh.constants import PROCESSED_RESULTS, TABLE71_BLENDS_NAMES
from soh.liu.pikan_author_honest_blends import smooth
from soh.liu.pikan_causal_blend_search import scoreable
from soh.liu.pikan_xjtu_b1_robust_loss import postprocess
from soh.liu.pikan_xjtu_shape_smoothing import physical_smooth
from soh.metrics import pooled_scores
from soh.release.evaluation import metrics_on_liu


# The remaining history candidates combine learned stages, filters or multiple checkpoints.
SINGLE_MODELS = set("""
    CatBoost_raw CatBoost_history ExtraTrees_history HistGB_physical MLP_history
    Offline_PolyRidge PhysicsKAN Ridge_charge TransferRidge ProfileCatBoost
    ProfileExtraTrees ProfileCurveNeighbor1 ProfileCurveNeighbor3 ProfileSplineRidge RelativeAgeSpline
""".split())


def selection_folders(root, group):
    profile = root / "full_history_profiles" / group
    compact = root / "full_history_compact" / group
    if not (compact / "selection.json").exists():
        lock, = (root / "full_history_compact_shards").glob(f"*/{group}/selection.json")
        compact = lock.parent
    return [profile, compact]


def select_single(folders, split, frame):
    candidates = []
    predictions = {}
    keep = scoreable(frame)
    target = frame.loc[keep, "target"].to_numpy()
    for folder in folders:
        lock = json.loads((folder / "selection.json").read_bytes())
        if lock["folds"] != split["validation_folds"] or lock["test_targets_used_for_selection"]:
            raise ValueError(f"{folder}: unexpected validation provenance")
        raw = pd.read_csv(folder / "oof_predictions.csv")
        pd.testing.assert_frame_equal(raw[["cell", "cycle"]], frame[["cell", "cycle"]])
        for model, policy in lock["filters"].items():
            prediction = smooth(frame, raw[model].to_numpy(), policy)
            predictions[model] = prediction
            if model in SINGLE_MODELS:
                candidates.append((*pooled_scores(target, prediction[keep]), model, folder, policy))
    if not candidates or len({c[2] for c in candidates}) != len(candidates):
        raise ValueError("Missing or repeated standalone OOF candidates")
    return min(candidates), len(candidates), predictions


def archived_macro(group, plan, folders, root):
    compact = PROCESSED_RESULTS / "full_history/compact_five" / f"{group}.json"
    if compact.is_file():
        lock = json.loads(compact.read_bytes())
        row, = lock["subsets"]
        if row["recipe"] != plan["recipe"] or row["weights_pct"] != plan["weights_pct"]:
            raise ValueError(f"{group}: archived compact recipe differs from the refit")
        if lock["calibration"]:
            return None, None, "OOF available before the final sensor-profile correction only"
    else:
        archives = [folder / "selection.json" for folder in folders]
        archives += [root / "xjtu_transfer_physics/b1_robust_loss/selection.json",
                     root / "xjtu_transfer_physics/retrospective/XJTU_B6/selection.json"]
        matched, = (p for p in archives if hashlib.sha256(p.read_bytes()).hexdigest()
                    == plan["published_selection_sha256"])
        lock = json.loads(matched.read_bytes())
        if "robust" in plan:
            row = lock["choices"][plan["recipe"]]
            assert row == plan["robust"]
            return row["rmse"], row["mape"], "OOF, archived checkpoint and postprocessing"
        row, = (recipe for recipe in lock["subsets"] if recipe["recipe"] == plan["recipe"])
        if row["weights_pct"] != plan["weights_pct"]:
            # The B6 transfer lock refers to an earlier frozen blend as one candidate.
            previous = json.loads((root / "xjtu_batch_improvement/retrospective" / group / "selection.json").read_bytes())
            source, = (r for r in previous["subsets"] if r["recipe"] == "incumbent")
            if row["weights_pct"] != {"PriorBlend": 100} or source["weights_pct"] != plan["weights_pct"]:
                raise ValueError(f"{group}: validation recipe differs from the refit")
    return row["validation_rmse"], row["validation_mape"], "OOF, measured SoH, macro across development batteries"


def validation_frame(root, group, split):
    frame = pd.read_csv(root / "causal_blend_search" / group / "validation_predictions.csv",
                        usecols=["cell", "cycle", "observable", "target", "fold"], dtype={"target": np.float32})
    if frame.duplicated(["cell", "cycle"]).any() or not frame.cell.map(split["validation_folds"]).equals(frame.fold):
        raise ValueError(f"{group}: invalid OOF folds or repeated cycle keys")
    return frame


def ensemble_forecast(group, plan, root, frame, bank):
    if group == "XJTU_B5":
        path = PROCESSED_RESULTS / "selections/b5_profile_oof.csv.gz"
        if not path.is_file():
            return None
        replay = pd.read_csv(path, dtype={"target": np.float32})
        identity = ["cell", "cycle", "fold", "observable", "target"]
        if len(replay) != len(frame):
            raise ValueError(f"{group}: nested validation replay has a different number of rows")
        replay = replay.set_index(["cell", "cycle"], verify_integrity=True).loc[
            pd.MultiIndex.from_frame(frame[["cell", "cycle"]])].reset_index()
        pd.testing.assert_frame_equal(replay[identity], frame[identity])
        before, = json.loads((PROCESSED_RESULTS / "full_history/compact_five/XJTU_B5.json").read_bytes())["subsets"]
        kept = replay.loc[scoreable(frame)]
        np.testing.assert_allclose(
            wang_scores(kept.cell, kept.target.to_numpy(), kept.before.to_numpy()),
            [before["validation_rmse"], before["validation_mape"]], rtol=0, atol=3e-6,
        )
        return replay.prediction.to_numpy()
    if "robust" in plan:
        settings = plan["robust"]
        with np.load(root / "xjtu_transfer_physics/b1_robust_loss/oof.npz", allow_pickle=False) as archive:
            for key in ["cell", "cycle", "fold"]:
                np.testing.assert_array_equal(archive[key], frame[key])
            return postprocess(frame, archive[settings["name"]], settings["policy"])
    if "filters" in plan:
        return sum(weight / 100 * bank[name] for name, weight in plan["weights_pct"].items())

    def csv_predictions(path):
        rows = pd.read_csv(path)
        pd.testing.assert_frame_equal(rows[["cell", "cycle", "fold"]], frame[["cell", "cycle", "fold"]])
        return rows

    def regularize(pred):
        # The compact fitter filled gaps between scoreable rows before its fixed smoother.
        if group != "XJTU_B6":
            eligible = np.where(scoreable(frame), pred, np.nan)
            pred = pd.Series(eligible).groupby(frame.cell, sort=False).transform(
                lambda cell: cell.interpolate(limit_direction="both")).to_numpy()
        if isinstance(plan["smoothing"], list):
            return physical_smooth(frame, pred, tuple(plan["smoothing"]))
        return smooth(frame, pred, "center15") if group == "XJTU_B2" else pred

    causal = root / "causal_blend_search"
    parts = {name: bank[name] for name in plan.get("profile_filters", {})}
    base = csv_predictions(causal / "all_filter_blend_audit" / group / "validation_predictions.csv")
    added = csv_predictions(causal / "wide_blend_5_to_10" / group / "added_oof_predictions.csv")
    for name, policy in plan["wide_filters"].items():
        raw = base[name] if name in base else added[name]
        parts[name] = regularize(smooth(frame, raw.to_numpy(), policy))
    if plan.get("offline_filters"):
        folder = causal / "author_pikan_blends/offline" / group
        raw = csv_predictions(folder / "author_oof_predictions.csv")
        tuned = csv_predictions(folder / "hyperparameter_oof_predictions.csv")
        for name, policy in plan["offline_filters"].items():
            values = tuned[name] if name in tuned else raw[name]
            parts[name] = regularize(smooth(frame, values.to_numpy(), policy))
    if "transfer_filter" in plan:
        path = root / "xjtu_transfer_physics/retrospective" / group / "pooled_oof.npz"
        with np.load(path, allow_pickle=False) as source:
            for key in ["cell", "cycle", "fold"]:
                np.testing.assert_array_equal(source[key], frame[key])
            pred = smooth(frame, source["TransferRidge"], plan["transfer_filter"])
        parts["TransferRidge"] = physical_smooth(frame, pred, tuple(plan["smoothing"]))
    if "medium" in plan:
        folder = causal / "author_pikan_blends/causal" / group
        settings = plan["medium"]
        tuned = csv_predictions(folder / "hyperparameter_oof_predictions.csv")
        raw = tuned if settings["configuration"] in tuned else csv_predictions(folder / "author_oof_predictions.csv")
        parts[settings["model"]] = regularize(smooth(frame, raw[settings["configuration"]].to_numpy(), settings["filter"]))
        settings = plan["soft_opt"]
        with np.load(root / "validation_upgrade" / group / "grouped_predictions.npz", allow_pickle=False) as source:
            for key, col in [("cells", "cell"), ("cycle", "cycle"), ("folds", "fold")]:
                np.testing.assert_array_equal(source[key], frame[col])
            parts["PIKAN_Opt_soft_age"] = regularize(smooth(frame, source[settings["snapshot"]], settings["filter"]))
    if set(parts) != set(plan["weights_pct"]):
        raise ValueError(f"{group}: missing ensemble OOF components")
    return sum(weight / 100 * parts[name] for name, weight in plan["weights_pct"].items())


def build(archive, refit):
    splits = json.loads((PROCESSED_RESULTS / "full_history/folds.json").read_bytes())
    plans = json.loads((PROCESSED_RESULTS / "final_replay/refit_protocol.json").read_bytes())["liu"]
    # Finish all selections before loading any held-out labels or forecasts.
    selected = {}
    for group in TABLE71_BLENDS_NAMES:
        folders = selection_folders(archive, group)
        valid = validation_frame(archive, group, splits[group])
        winner, count, bank = select_single(folders, splits[group], valid)
        mr, mm, status = archived_macro(group, plans[group], folders, archive)
        keep = scoreable(valid)
        prediction = ensemble_forecast(group, plans[group], archive, valid, bank)
        ensemble = (None, None, status)
        if prediction is not None:
            truth = valid.loc[keep, "target"].to_numpy()
            forecast = prediction[keep]
            if group == "XJTU_B5":
                status = "Pooled OOF after nested cross-fitted sensor-profile correction; baseline checked"
            else:
                np.testing.assert_allclose(wang_scores(valid.loc[keep, "cell"], truth, forecast), (mr, mm),
                                           atol=3e-6, rtol=0, err_msg=group)
                status = "Pooled OOF on measured cycles; archived macro reproduced"
            ensemble = (*pooled_scores(truth, forecast), status)
        selected[group] = (winner, count, int(keep.sum()), ensemble)

    reference = pd.read_csv(refit / "liu_test_predictions.csv", dtype={"target": np.float32})
    liu = pd.read_csv(PROCESSED_RESULTS / "full_refit/liu.csv").set_index("label")
    wang = pd.read_csv(PROCESSED_RESULTS / "author_refit/wang_archive.csv").set_index("group")
    records = []
    for group, (winner, n_candidates, validation_rows, ensemble) in selected.items():
        vr, vm, model, folder, smooth = winner
        test = reference.loc[reference.label.eq(group)]
        held = pd.read_csv(folder / "test_rows_without_labels.csv")
        split = splits[group]
        if (set(test.cell) != set(split["test_cells"]) or set(held.cell) != set(test.cell)
                or set(held.cell) & set(split["validation_folds"])):
            raise ValueError(f"{group}: battery split differs from the release")
        with np.load(folder / "base_predictions_without_labels.npz", allow_pickle=False) as bank:
            forecast = held.assign(prediction=bank["base"][:, bank["candidate_names"].tolist().index(model)])
        aligned, liu_errors, excluded = metrics_on_liu(test, forecast)
        # Reproduce the published ensemble on exactly these rows under both scoring conventions.
        _, liu_control, _ = metrics_on_liu(test, test.rename(columns={"recharge": "prediction"}))
        target = test.target.to_numpy()
        wang_control = wang_scores(test.cell, target, test.recharge.to_numpy())
        np.testing.assert_allclose(liu_control, liu.loc[group, ["recharge_rmse", "recharge_mape"]].to_numpy(float), atol=1e-8, rtol=0)
        np.testing.assert_allclose(wang_control, wang.loc[group, ["recharge_rmse_pp", "recharge_mape_pct"]].to_numpy(float), atol=1e-8, rtol=0)
        assert len(test) == liu.loc[group, "matched_cycles"] == wang.loc[group, "matched_rows"]
        assert len(test) - excluded == liu.loc[group, "scored_cycles"]
        for protocol, pair, count in [
            ("Liu PIKAN · offline", liu_errors, len(test) - excluded),
            ("Wang PINN · offline", wang_scores(test.cell, target, aligned), len(test)),
        ]:
            records.append(dict(protocol=protocol, group=group, model=model, rmse_pp=pair[0], mape_pct=pair[1],
                                validation_rmse_pp=vr, validation_mape_pct=vm, validation_rows=validation_rows,
                                validation_aggregation="pooled_cycles", our_val_rmse=ensemble[0],
                                our_val_mape=ensemble[1], ensemble_validation_status=ensemble[2],
                                author_val_rmse=None, author_val_mape=None, validation_candidates=n_candidates,
                                validation_cells=len(split["validation_folds"]), test_cells=test.cell.nunique(),
                                matched_cycles=len(test), scored_cycles=count, filter=smooth,
                                source=folder.relative_to(archive).as_posix()))
    return pd.DataFrame(records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True, help="Local pikan_table71 archive")
    cli.add_argument("--refit", type=Path, required=True, help="Latest published Liu offline refit directory")
    cli.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "selections/offline_single.csv")
    args = cli.parse_args()
    build(args.archive, args.refit).to_csv(args.output, index=False)
