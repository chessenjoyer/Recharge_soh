"""Fit robust supervised losses within the author PIKAN architecture on XJTU B1."""

from argparse import ArgumentParser
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from soh.liu.pikan_author_honest_blends import adjacent_pairs
from soh.liu.pikan_group_ensembles import EnsembleSearch
from soh.liu.pikan_validation_upgrade import exact_recipe
from soh.liu.pikan_xjtu_shape_smoothing import oof, physical_smooth
from soh.liu.pikan_all_blend_subsets import Validation, evaluate_forecasts
from recharge_baseline.pikan_catboost import author_module
from soh.liu.transfer_models import data_for, opt_features, save_oof
from soh.liu.pikan_xjtu_transfer_physics import read_oof
from soh.liu.pikan_xjtu_batch_improvement import dataset, weighted_forecast
from soh.liu.pikan_causal_blend_search import scoreable
from soh.liu.pikan_author_honest_blends import smooth
from soh.liu.pikan_group_ensembles import write_json
from soh.constants import (
    XJTU_B1_ROBUST_LOSS_CONTROL as CONTROL,
    XJTU_B1_ROBUST_LOSS_FOLDER as FOLDER,
    XJTU_B1_ROBUST_LOSS_LABEL as LABEL,
    XJTU_B1_ROBUST_LOSS_LOSSES as LOSSES,
    XJTU_B1_ROBUST_LOSS_POLICIES as POLICIES,
    XJTU_B1_ROBUST_LOSS_SNAPSHOTS as SNAPSHOTS,
    XJTU_SHAPE_SMOOTHING_SOURCE as SOURCE,
)


def train(model_class, frame, training, evaluation, loss_name, *, snapshots=SNAPSHOTS, batch_size=256,
          device="cuda", pair_indices=None):
    device = torch.device(device)
    left, right = adjacent_pairs(frame, scoreable(frame))
    if pair_indices is not None:
        left, right = pair_indices
    targets = frame.target.to_numpy(dtype=np.float32)[:, None]
    x1, x2, y1, y2 = [torch.as_tensor(a, device=device) for a in
                      (training[left], training[right], targets[left], targets[right])]
    settings = SimpleNamespace(save_folder=None, log_dir=None, alpha=.03, beta=.3, warmup_epochs=min(20, snapshots[-1] // 3),
                               warmup_lr=.0015, epochs=snapshots[-1], lr=.01, final_lr=.0002, lr_F=.001)
    torch.manual_seed(42)
    random = torch.Generator(device=device).manual_seed(420)
    model = model_class(settings)
    z = torch.as_tensor(evaluation, device=device, dtype=torch.float32)
    forecasts = {}
    try:
        for ep in range(1, snapshots[-1] + 1):
            model.train()
            for ids in torch.randperm(len(left), generator=random, device=device).split(batch_size):
                u, residual = model.forward(torch.cat((x1[ids], x2[ids])))
                a, b = u.chunk(2)
                ratios = torch.cat(((a-y1[ids])/y1[ids], (b-y2[ids])/y2[ids]))
                if loss_name == "RelativeHuber":
                    estimation = .024 * F.smooth_l1_loss(ratios, torch.zeros_like(ratios), beta=.012)
                else:
                    estimation = .024 * (torch.sqrt(ratios.square() + .012**2) - .012).mean()
                physics = residual.square().mean()
                direction = F.relu((b-a) * (y1[ids]-y2[ids])).sum()
                loss = estimation + model.alpha * physics + model.beta * direction
                model.optimizer1.zero_grad(set_to_none=True)
                model.optimizer2.zero_grad(set_to_none=True)
                loss.backward()
                model.optimizer1.step()
                model.optimizer2.step()
            model.scheduler.step()
            if ep in snapshots:
                model.eval()
                with torch.inference_mode():
                    forecasts[str(ep)] = torch.cat([model.predict(chunk).ravel() for chunk in z.split(4096)]).cpu().numpy()
    finally:
        model.clear_logger()
    forecasts["mean"] = np.mean(list(forecasts.values()), axis=0)
    return forecasts


def validate(cohort, model_class):
    frame = cohort.frame
    data = opt_features(frame, cohort.views)
    folds = frame.cell.map(cohort.folds).to_numpy()
    results = {f"{loss}:{ep}": np.full(len(frame), np.nan) for loss in LOSSES for ep in (*map(str, SNAPSHOTS), "mean")}
    for fold in (1, 2, 3):
        fit = folds != fold
        rows = frame.loc[fit].reset_index(drop=True)
        assert set(rows.cell).isdisjoint(frame.loc[~fit, "cell"])
        for loss in LOSSES:
            for snap, scores in train(model_class, rows, data[fit], data[~fit], loss).items():
                results[f"{loss}:{snap}"][~fit] = scores
        print(f"Robust PIKAN B1 validation fold {fold}/3", flush=True)
    save_oof(FOLDER / "oof.npz", frame, cohort.folds, results)


def postprocess(frame, raw, policy):
    return physical_smooth(frame, raw, (512, 0, .006)) if policy == "shape" else smooth(frame, raw, policy)


def select(cohort):
    frame = cohort.frame
    keep = scoreable(frame)
    learning = frame.loc[keep].reset_index(drop=True)
    raw = read_oof(FOLDER / "oof.npz", cohort)
    variants = {(name, policy): postprocess(frame, pred, policy)[keep] for name, pred in raw.items() for policy in POLICIES}
    val = Validation(learning, cohort.folds, variants)
    cost, rmse, mape, _ = val.costs(np.eye(len(variants)), 1)
    ranked = sorted([dict(name=key[0], policy=key[1], cost=float(cost[i]), rmse=float(rmse[i]), mape=float(mape[i]))
                     for i, key in enumerate(variants)], key=lambda row: row["cost"])
    pd.DataFrame(ranked).to_csv(FOLDER / "validation.csv", index=False)
    choices = {loss: next(row for row in ranked if row["name"].startswith(loss + ":")) for loss in LOSSES}
    before = (SOURCE / LABEL / "selection.json").read_bytes()
    historical = oof(LABEL, cohort, json.loads(before))[CONTROL]
    bank = {CONTROL: historical[keep], **{loss: variants[row["name"], row["policy"]] for loss, row in choices.items()}}
    search = EnsembleSearch(Validation(learning, cohort.folds, bank), tuple(bank))
    singles = [exact_recipe(search, {name: 100}) for name in bank]
    tested = singles + search.run(singles)
    best_blend = min((row for row in tested if set(row["weights_pct"]) & set(LOSSES)), key=search.rank)
    recipes = [row | {"recipe": next(iter(row["weights_pct"]))} for row in singles]
    recipes.append(best_blend | {"recipe": "validated_robust_blend"})
    write_json(FOLDER / "selection.json", dict(choices=choices, folds=cohort.folds,
                 parent_sha256=hashlib.sha256(before).hexdigest(), subsets=recipes))


def test(cohort, model_class):
    payload = (FOLDER / "selection.json").read_bytes()
    lock = json.loads(payload)
    assert cohort.folds == lock["folds"]
    parent = SOURCE / LABEL
    before = (parent / "selection.json").read_bytes()
    assert hashlib.sha256(before).hexdigest() == lock["parent_sha256"]
    held, views, paths = dataset(LABEL, test=True)
    assert set(held.cell).isdisjoint(cohort.frame.cell)
    pd.testing.assert_frame_equal(held, pd.read_csv(parent / "test_rows_without_labels.csv"), check_exact=True)
    with np.load(parent / "base_predictions_without_labels.npz", allow_pickle=False) as cache:
        names = cache["candidate_names"].tolist()
        bank = dict(zip(names, cache["base"].T, strict=True))
    control = next(row["weights_pct"] for row in json.loads(before)["subsets"] if row["recipe"] == CONTROL)
    predictions = {CONTROL: weighted_forecast(bank, control)}
    x = opt_features(cohort.frame, cohort.views)
    z = opt_features(held, views)
    for name, row in lock["choices"].items():
        _, snapshot = row["name"].split(":")
        raw = train(model_class, cohort.frame, x, z, name)[snapshot]
        predictions[name] = postprocess(held, raw, row["policy"])
    evaluate_forecasts(LABEL, tuple(predictions), payload, held, predictions, paths, FOLDER)
    pd.read_csv(FOLDER / "all_subset_metrics.csv").to_csv(FOLDER / "comparison.csv", index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "test"), required=True)
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cohort = data_for([LABEL])[LABEL]
    module = author_module()
    module.device = "cuda"
    with threadpool_limits(limits=2):
        if args.stage == "train":
            validate(cohort, module.PIKAN_opt)
            select(cohort)
        else:
            test(cohort, module.PIKAN_opt)


if __name__ == "__main__":
    main()
