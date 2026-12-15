"""Transfer Peng's published, untuned GBDT to the common six-regime XJTU training pool."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from experiments.xjtu_pooled.protocol import GROUPS, KEY, NOMINAL_AH, Protocol, flatten
from soh.constants import PROCESSED_RESULTS, XJTU_PENG2026_COMMIT
from soh.cycle_data import verify_commit
from soh.metrics import pooled_scores, summarize
from soh.peng.data import context_features, targets, training_context


VIEWS = ("raw", "srl", "history")
PREVIOUS = Path(__file__).parents[1] / "xjtu_pooled/results"
RESULTS = Path(__file__).parent / "results"


def forecasts(protocol, source, held, seed):
    indices, sample = training_context(protocol.api, targets(source, NOMINAL_AH), seed)
    if len(indices) != min(2048, sum(len(cell.rows) for cell in source)):
        raise ValueError("Unexpected Peng context size")
    x, y, z = context_features(source, held, protocol.api, seed, sample, NOMINAL_AH, VIEWS)
    out = protocol.rows(held).set_index(KEY, verify_integrity=True)
    for view in VIEWS:
        # The same fit_predict_gbdt called by bexp56: HistGradientBoostingRegressor(random_state=seed).
        out[view] = protocol.api.models["gbdt"](x[view], y, z[view], seed)
    out["target"] = targets(held, NOMINAL_AH)
    return out, sample["sample_sha256"]


def measure(frame, seed):
    rows = []
    for group, part in frame.groupby(level="group"):
        for view in VIEWS:
            metric, _ = summarize(part.index.get_level_values("cell"), part.target, part[view])
            rows.append(dict(group=group, model="GBDT " + view, seed=seed,
                             test_rmse_pp=metric["macro_rmse_pp"], test_mape_pct=metric["macro_mape_pct"]))
    return rows


def satellite_history(protocol, artifacts, output):
    import torch
    from tabpfn import TabPFNRegressor
    from soh.constants import TABPFN_ESTIMATORS, TABPFN_V3_CHECKPOINT, TABPFN_V3_SHA256
    from soh.cycle_data import sha256
    from soh.peng.evaluation import predict_fixed_batches

    ckpt = artifacts / "article_sources/tabpfn_v3" / TABPFN_V3_CHECKPOINT
    if not torch.cuda.is_available() or sha256(ckpt) != TABPFN_V3_SHA256:
        raise RuntimeError("Satellite TabPFN history requires CUDA and the local v3 default checkpoint")
    torch.set_num_threads(2)
    oof, test, audit = [], [], []
    for fold, seed in [*((k, 42) for k in range(3)), *((None, k) for k in range(5))]:
        train, held = protocol.split(fold)
        source, query = flatten(train), held["XJTU-satellite"]
        _, sample = training_context(protocol.api, targets(source, NOMINAL_AH), seed)
        x, y, z = context_features(source, query, protocol.api, seed, sample, NOMINAL_AH, ("history",))
        if x["history"].shape != (2048, 81):
            raise ValueError("Unexpected TabPFN feature width or training context")
        model = TabPFNRegressor(model_path=ckpt, device="cuda", random_state=seed, n_estimators=TABPFN_ESTIMATORS,
                                fit_mode="fit_with_cache", ignore_pretraining_limits=True)
        model.fit(x["history"], y)
        pieces, offset, delta = [], 0, 0.
        for cell in query:
            end = offset + len(cell.rows)
            pred, change = predict_fixed_batches(model, z["history"][offset:end], x["history"][:256], audit=True)
            pieces.append(pred)
            offset, delta = end, max(delta, change)
        frame = protocol.rows(query).set_index(KEY).assign(pred=np.concatenate(pieces), target=targets(query, NOMINAL_AH))
        if fold is None:
            scores = summarize(frame.index.get_level_values("cell"), frame.target, frame.pred)[0]
            r, m = scores["macro_rmse_pp"], scores["macro_mape_pct"]
            test.append((r, m))
        else:
            r, m = pooled_scores(frame.target, frame.pred)
            oof.append(frame.assign(fold=fold))
        audit.append(dict(stage="test" if fold is None else "validation", fold=fold, seed=seed, **sample,
                          query_rows=len(frame), rmse_pp=r, mape_pct=m, max_neighbor_delta_soh=delta))
        print(f"TabPFN satellite fold={fold} seed={seed} rows={len(frame)}", flush=True)
        del model
    dev = pd.concat(oof, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(dev.index, protocol.rows(protocol.development["XJTU-satellite"]).set_index(KEY).sort_index().index)
    np.testing.assert_array_equal(dev.fold, dev.index.get_level_values("cell").map(protocol.fold_of))
    val_rmse, val_mape = pooled_scores(dev.target, dev.pred)
    test_rmse, test_mape = np.median(test, axis=0)
    pd.DataFrame(audit).to_csv(output / "peng_satellite_history_seeds.csv", index=False)
    return dict(val_rmse_pp=val_rmse, val_mape_pct=val_mape, test_rmse_pp=test_rmse, test_mape_pct=test_mape)


def saved_history(output):
    path = output / "peng_satellite_history_seeds.csv"
    if not path.is_file():
        return None
    table = pd.read_csv(path)
    dev, test = table.query("stage == 'validation'").sort_values("fold"), table.query("stage == 'test'").sort_values("seed")
    if list(dev.fold) != [0, 1, 2] or list(test.seed) != list(range(5)) or dev.query_rows.sum() != 4683:
        raise ValueError("Incomplete satellite history reference")
    return dict(val_rmse_pp=np.sqrt(np.average(dev.rmse_pp**2, weights=dev.query_rows)),
                val_mape_pct=np.average(dev.mape_pct, weights=dev.query_rows),
                test_rmse_pp=test.rmse_pp.median(), test_mape_pct=test.mape_pct.median())


def run(artifacts, output, include_history):
    upstream = artifacts / "article_sources/peng_srl_soh"
    verify_commit(upstream, XJTU_PENG2026_COMMIT)
    protocol = Protocol(artifacts)
    output.mkdir(parents=True, exist_ok=True)
    extra = satellite_history(protocol, artifacts, output) if include_history else saved_history(output)
    archive = upstream / "results/battery"
    old = json.loads((archive / "bexp56_strict_rerun_summary.json").read_bytes())["per_unit"]
    baseline = pd.read_csv(PROCESSED_RESULTS / "peng_online_selection/comparison.csv").set_index("group")
    context = pd.read_csv(PREVIOUS / "tabpfn_by_seed.csv").query("mode == 'pooled_blind'")
    validation, tests, local_tests = [], [], []
    for fold, seed in [*((k, 42) for k in range(3)), *((None, k) for k in range(5))]:
        source, held = map(flatten, protocol.split(fold))
        frame, digest = forecasts(protocol, source, held, seed)
        if fold is not None:
            validation.append(frame.assign(fold=fold))
        else:
            if set(context.loc[context.seed == seed, "context_sha256"]) != {digest}:
                raise ValueError("Training context differs from pooled TabPFN")
            tests.extend(measure(frame, seed))
            local_source, local_held = protocol.split(None)
            for group in GROUPS:
                local_frame, _ = forecasts(protocol, local_source[group], local_held[group], seed)
                local_tests.extend(measure(local_frame, seed))
        print(f"fold={fold} seed={seed} rows={len(frame)}", flush=True)
    oof = pd.concat(validation, verify_integrity=True).sort_index()
    expected = protocol.rows(flatten(protocol.development)).set_index(KEY).sort_index()
    pd.testing.assert_index_equal(oof.index, expected.index)
    np.testing.assert_array_equal(oof.fold, oof.index.get_level_values("cell").map(protocol.fold_of))
    test = pd.DataFrame(tests).groupby(["group", "model"])[["test_rmse_pp", "test_mape_pct"]].median()
    local_fit = pd.DataFrame(local_tests).groupby(["group", "model"])[["test_rmse_pp", "test_mape_pct"]].median()
    rows = []
    for group, part in oof.groupby(level="group"):
        for view in VIEWS:
            model = "GBDT " + view
            vr, vm = pooled_scores(part.target, part[view])
            tr, tm = test.loc[(group, model)]
            local = 100 * old[group]["gbdt|" + view]["median"]
            lr, lm = local_fit.loc[(group, model)]
            rows.append(dict(group=group, pooled_model=model, val_rmse_pp=vr, val_mape_pct=vm,
                             test_rmse_pp=tr, test_mape_pct=tm, local_archive_rmse_pp=local,
                             local_same_env_rmse_pp=lr, local_same_env_mape_pct=lm,
                             pooled_minus_local_same_env_rmse_pp=tr-lr, pooled_minus_local_archive_rmse_pp=tr-local,
                             sklearn_version=sklearn.__version__, status="refit"))
    tab = pd.read_csv(PREVIOUS / "tabpfn_probe.csv").set_index(["group", "mode"])
    tab_archive = json.loads((archive / "bexp60_strict_tabpfn_cpu_summary.json").read_bytes())["per_unit"]
    for group in GROUPS:
        name = baseline.loc[group, "paper_model"]
        if name == "TabPFN raw":
            scores = tab.loc[(group, "pooled_blind"), ["val_rmse_pp", "val_mape_pct", "test_rmse_pp", "test_mape_pct"]]
            local = tab.loc[(group, "separate")]
            archive_rmse = 100 * tab_archive[group]["raw"]["median"]
            rows.append(dict(group=group, pooled_model=name, **scores.to_dict(), status="archived pooled raw",
                             local_same_env_rmse_pp=local.test_rmse_pp, local_same_env_mape_pct=local.test_mape_pct,
                             local_archive_rmse_pp=archive_rmse, pooled_minus_local_archive_rmse_pp=scores.test_rmse_pp-archive_rmse,
                             pooled_minus_local_same_env_rmse_pp=scores.test_rmse_pp-local.test_rmse_pp))
        elif name == "TabPFN history":
            if extra is None:
                rows.append(dict(group=group, pooled_model=name, status="pooled history not requested"))
            else:
                local = 100 * tab_archive[group]["history"]["median"]
                rows.append(dict(group=group, pooled_model=name, status="refit pooled history", **extra,
                                 local_archive_rmse_pp=local, pooled_minus_local_archive_rmse_pp=extra["test_rmse_pp"]-local))
    result = pd.DataFrame(rows).merge(baseline[["paper_model", "paper_rmse_pp"]], left_on="group",
                                      right_index=True, validate="many_to_one")
    result["matches_table10_model"] = result.pooled_model == result.paper_model
    result["pooled_minus_table10_rmse_pp"] = (result.test_rmse_pp-result.paper_rmse_pp).where(result.matches_table10_model)
    result.sort_values(["group", "pooled_model"]).to_csv(output / "peng_pooled_reference.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--include-satellite-history", action="store_true", help="Compute the GPU TabPFN history reference")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.artifacts.resolve(), args.output, args.include_satellite_history)
