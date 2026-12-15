"""Train-only scaled regressors and causal filters on six prespecified Peng cohorts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures
from threadpoolctl import threadpool_limits

from soh.metrics import summarize
from soh.cell_similarity import CONFIGS as DONOR_CONFIGS, predict_by_similarity
from soh.constants import XJTU_PENG2026_COMMIT
from soh.cycle_data import verify_commit
from soh.peng.data import (
    WANG_DATA_COMMIT,
    article_archive,
    author_api,
    cell_rows,
    nominal_capacity,
    read_cells,
    source_folds,
    split_paths,
    targets,
    training_context,
)
from soh.peng.history import KEY, align, ema, segments_for, smoothed
from soh.peng.evaluation import paired_intervals

UNITS = ("XJTU-2C", "XJTU-3C", "XJTU-RW", "TJU-1", "TJU-3", "MIT")
# View, kernel bandwidth multiplier, ridge penalty. All candidates use the same label budget.
KERNELS = {"krr_raw": ("raw", 1., .025), "krr_history": ("history", 1., .025),
           "krr_local": ("history", .35, .01), "krr_smooth": ("history", 2., .1)}
MODELS = (*KERNELS, "extra_history")
EXTENDED = ("gbdt_raw", "gbdt_srl", "gbdt_history", "quadratic_raw")
LATENT = {"pls_quad_raw": ("raw", 4), "pls_quad_history": ("history", 4),
          "pls_kernel_raw": ("raw", 6), "pls_kernel_history": ("history", 6)}
SPANS = (1, 5, 15, 45)
FRACTIONS = (0., .15, .35, .6, 1.)
MEASURES = ["macro_rmse_pp", "macro_mape_pct"]


def features(cells, view):
    blocks = []
    for cell in cells:
        signal = cell.X
        cols = [signal, np.log1p(cell.rows)[:, None]]
        if view == "history":
            slow = ema(signal, 24)
            cols.extend([slow, signal - ema(signal, 5), slow - signal[:1]])
        blocks.append(np.column_stack(cols))
    return np.concatenate(blocks)


def forecasts(source, query, nominal, author, seed, names, expected, *, equal_donors=False):
    y = targets(source, nominal)
    ids, _ = training_context(author, y, seed, expected)
    donors = sorted(set(names).intersection(DONOR_CONFIGS))
    output = predict_by_similarity(source, query, ids, y[ids], donors, equal_donors=equal_donors) if donors else {}
    trend_names = sorted(n for n in names if n.startswith("trend_"))
    if trend_names:
        from soh.trend_constraint import fit_predictions
        output.update(fit_predictions(source, query, ids, y[ids], seed, trend_names))
    paper_models = sorted(set(names) & set(EXTENDED))
    if paper_models:
        raw = np.concatenate([c.X for c in source])
        scaler = MinMaxScaler(feature_range=(-1, 1)).fit(raw[ids])
        for name in paper_models:
            view = name.split("_")[1]
            def matrix(cells):
                return np.concatenate([author.build_xy(scaler.transform(c.X), view, "scaled200") for c in cells])
            x, z = matrix(source)[ids], matrix(query)
            if name == "quadratic_raw":
                poly = PolynomialFeatures(2, include_bias=False)
                output[name] = Ridge(alpha=.5).fit(poly.fit_transform(x), y[ids]).predict(poly.transform(z))
            else:
                output[name] = author.models["gbdt"](x, y[ids], z, seed)
    for view in ("raw", "history"):
        selected = sorted(n for n in names if
                          (n in MODELS and KERNELS.get(n, ("history",))[0] == view)
                          or (n in LATENT and LATENT[n][0] == view))
        if not selected:
            continue
        train = features(source, view)[ids]
        scaler = MinMaxScaler(feature_range=(-1, 1)).fit(train)
        x, z = scaler.transform(train), scaler.transform(features(query, view))
        for name in (n for n in selected if n in LATENT):
            projection = PLSRegression(n_components=LATENT[name][1], scale=False).fit(x, y[ids])
            latent = projection.transform(x)
            incoming = projection.transform(z)
            if name.startswith("pls_quad"):
                poly = PolynomialFeatures(2, include_bias=False)
                output[name] = Ridge(alpha=.2).fit(poly.fit_transform(latent), y[ids]).predict(poly.transform(incoming))
            else:
                linear = Ridge(alpha=.2).fit(latent, y[ids])
                width = max(np.median(pdist(latent[::max(len(ids)//320, 1)], "sqeuclidean")), 1e-8)
                kernel = np.exp(-cdist(latent, latent, "sqeuclidean")/width)
                kernel.flat[::len(ids)+1] += .02
                alpha = cho_solve(cho_factor(kernel), y[ids] - linear.predict(latent))
                output[name] = linear.predict(incoming)
                for i in range(0, len(incoming), 512):
                    sl = slice(i, i+512)
                    output[name][sl] += np.exp(-cdist(incoming[sl], latent, "sqeuclidean")/width) @ alpha
        if "extra_history" in selected:
            tree = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=2, max_features=.85,
                                       n_jobs=2, random_state=seed).fit(x, y[ids])
            output["extra_history"] = tree.predict(z)
        kernels = [n for n in selected if n in KERNELS]
        if not kernels:
            continue
        trend = Ridge(alpha=1.).fit(x, y[ids])
        residual = y[ids] - trend.predict(x)
        d = cdist(x, x, "sqeuclidean")
        bandwidth = max(np.median(pdist(x[::max(1, len(x)//320)], "sqeuclidean")), 1e-8)
        for name in kernels:
            _, width, penalty = KERNELS[name]
            kernel = np.exp(-d / (width * bandwidth))
            kernel.flat[::len(x)+1] += penalty
            weights = cho_solve(cho_factor(kernel), residual)
            output[name] = trend.predict(z)
            for i in range(0, len(z), 512):
                sl = slice(i, i+512)
                output[name][sl] += np.exp(-cdist(z[sl], x, "sqeuclidean") / (width * bandwidth)) @ weights
    return output


def mixture(weights, candidate, fraction):
    if not fraction:
        return weights.copy()
    if fraction == 1:
        return {candidate: 1.}
    kept = weights.copy()
    while len(kept) + any(k.startswith("tabm_") for k in kept) + 1 > 5:
        del kept[min(kept, key=kept.get)]
    total = sum(kept.values())
    return {**{k: v * (1-fraction) / total for k,v in kept.items()}, candidate: fraction}


def robust_mix(table, weights, threshold_pp):
    """Downweight extreme component forecasts at this cycle only."""
    values = table[list(weights)].to_numpy()
    if not threshold_pp:
        return values @ np.array(list(weights.values()))
    distance = np.abs(values - np.median(values, axis=1, keepdims=True))
    reliability = np.clip((threshold_pp / 100) / np.maximum(distance, 1e-12), .15, 1.)
    adjusted = reliability * np.array(list(weights.values()))
    return (adjusted * values).sum(axis=1) / adjusted.sum(axis=1)


def select_unit(unit, source, nominal, author, base, tabm, weights, models, prior_span=1, robust=False):
    ids, rows = cell_rows(source)
    index = pd.MultiIndex.from_arrays([ids, rows], names=KEY)
    y = targets(source, nominal)
    table = align(pd.read_csv(base / "oof_predictions.csv.gz"), index, y)
    extra = align(pd.read_csv(tabm / "oof.csv.gz"), index, y)
    for name in weights:
        if name not in table and name in extra:
            table[name] = extra[name]
    needed = tuple(dict.fromkeys([*models, *(n for n in weights if n not in table)]))
    folds = json.loads((base / "selection.json").read_bytes())["folds"]
    for (training, valid), fold in zip(source_folds(source), folds, strict=True):
        if [c.cell_id for c in training] != fold["source"] or [c.cell_id for c in valid] != fold["valid"]:
            raise ValueError("OOF folds differ")
        subindex = pd.MultiIndex.from_arrays(cell_rows(valid), names=KEY)
        for name, pred in forecasts(training, valid, nominal, author, 0, needed, fold).items():
            table.loc[subindex, name] = pred
    if table[list(needed)].isna().any().any():
        raise ValueError("Missing OOF prediction")
    segments = segments_for(ids, rows)
    def loss(p):
        error = p - y
        return np.array([np.mean([np.sqrt(np.mean(error[s]**2)) for s in segments]),
                         np.mean([np.mean(np.abs(error[s])/y[s]) for s in segments])])
    baseline = sum(table[k].to_numpy()*v for k,v in weights.items())
    reference = loss(smoothed(baseline, segments, prior_span))
    best = dict(unit=unit, weights=weights, span=prior_span, source_objective=1.)
    trials = []
    if robust:
        original = smoothed(baseline, segments, prior_span)
        def fold_losses(pred):
            errors = pred - y
            rmse = np.array([np.sqrt(np.mean(errors[s] ** 2)) for s in segments])
            mape = np.array([np.mean(np.abs(errors[s]) / y[s]) for s in segments])
            names = [ids[s.start] for s in segments]
            return np.array([[np.mean(metric[np.isin(names, fold["valid"])]) for metric in (rmse, mape)]
                             for fold in folds])
        old_folds = fold_losses(original)
        for threshold in (.25, .75, 1.5):
            pred = smoothed(robust_mix(table, weights, threshold), segments, prior_span)
            ratio = loss(pred) / reference
            wins = int(np.all(fold_losses(pred) <= old_folds, axis=1).sum())
            trials.append(dict(unit=unit, threshold_pp=threshold, folds_both_better=wins,
                               oof_rmse_ratio=ratio[0], oof_mape_ratio=ratio[1]))
            if wins >= 2 and np.all(ratio <= 1.) and ratio.mean() < best["source_objective"] - 1e-8:
                best.update(threshold_pp=threshold, source_objective=float(ratio.mean()))
        return best, trials
    for name in models:
        for fraction in FRACTIONS:
            if not fraction and name != models[0]:
                continue
            w = mixture(weights, name, fraction)
            p = sum(table[k].to_numpy()*v for k,v in w.items())
            for span in SPANS:
                ratio = loss(smoothed(p, segments, span)) / reference
                cost = float(ratio.mean())
                trials.append(dict(unit=unit, model=name if fraction else "current", fraction=fraction,
                                   span=span, oof_rmse_ratio=ratio[0], oof_mape_ratio=ratio[1]))
                if np.all(ratio <= 1.) and cost < best["source_objective"] - 1e-8:
                    best = dict(unit=unit, weights=w, span=span, source_objective=cost)
    return best, trials


def evaluate(plan, source, test, nominal, author, base, tabm, oldplan, prior, ablate_similarity=False,
             per_cell=None, controls=()):
    cells, rows = cell_rows(test)
    index = pd.MultiIndex.from_arrays([cells, rows], names=KEY)
    segments = segments_for(cells, rows)
    truth = targets(test, nominal)
    traces = pd.read_csv(base / "test_predictions.csv.gz")
    previous = pd.read_csv(tabm / "test_predictions.csv.gz")
    contexts = json.loads((base / "contexts.json").read_bytes())
    report = []
    for seed in range(5):
        table = align(traces[traces.seed == seed], index, truth)
        ref = align(previous[previous.seed == seed], index, truth)
        table[oldplan["tabm"]] = ref.tabm
        original = sum(table[k].to_numpy()*w for k,w in oldplan["cell_bagged"].items())
        np.testing.assert_allclose(original, ref.new_cell_bagged, atol=3e-8, rtol=0)
        w = plan["weights"]
        required = (set(w) | set(prior["weights"]) | set(controls)).difference(table.columns)
        for k,v in forecasts(source, test, nominal, author, seed, required,
                             contexts[str(seed)]).items():
            table[k] = v
        incumbent = smoothed(sum(table[k].to_numpy()*v for k,v in prior["weights"].items()), segments, prior["span"])
        new = smoothed(sum(table[k].to_numpy()*v for k,v in w.items()), segments, plan["span"])
        if plan.get("threshold_pp"):
            new = smoothed(robust_mix(table, w, plan["threshold_pp"]), segments, plan["span"])
        predictions = {"current": incumbent, "challenger": new}
        predictions.update({name: table[name].to_numpy() for name in controls})
        if ablate_similarity:
            uniform = forecasts(source, test, nominal, author, seed, set(w).intersection(DONOR_CONFIGS),
                                contexts[str(seed)], equal_donors=True)
            altered = sum((uniform[k] if k in uniform else table[k].to_numpy())*v for k,v in w.items())
            predictions["equal_donors"] = smoothed(altered, segments, plan["span"])
        for role, pred in predictions.items():
            metric, details = summarize(cells, truth, pred)
            if per_cell is not None:
                per_cell.append(details.assign(unit=plan["unit"], seed=seed, model=role))
            report.append(dict(unit=plan["unit"], seed=seed, model=role, test_cells=len(test), **metric))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("author", "data", "base", "tabm", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--grid", choices=("kernel", "extended", "similarity", "similarity_latent", "trend", "robust"), default="extended")
    p.add_argument("--previous-run", type=Path, help="Prior frozen challenge output for follow-up studies")
    args = p.parse_args()
    verify_commit(args.author, XJTU_PENG2026_COMMIT)
    verify_commit(args.data.parent, WANG_DATA_COMMIT)
    author = author_api(args.author.resolve())
    archive, paper = article_archive(args.author)
    units = {u:(d,b) for u,d,b in author.data.FIT_UNITS}
    previous = {x["unit"]:x for x in json.loads((args.tabm/"selection.json").read_bytes())}
    priors = {u: dict(weights=x["cell_bagged"], span=1) for u,x in previous.items()}
    trend = args.grid == "trend"
    controls = ()
    if trend:
        import torch
        from soh.trend_constraint import MODES
        torch.set_num_threads(2)
        controls = MODES
    cohorts = ("XJTU-2C", "XJTU-3C") if trend else UNITS
    robust = args.grid == "robust"
    if robust:
        cohorts = ("XJTU-2C", "XJTU-3C", "TJU-3", "MIT")
    followup = args.grid in ("similarity", "similarity_latent", "trend", "robust")
    if followup:
        if args.previous_run is None:
            p.error("Pass the prior run to --previous-run")
        priors = {x["unit"]: x for x in json.loads((args.previous_run/"selection.json").read_bytes())}
    args.output.mkdir(parents=True, exist_ok=False)
    plans, trials, inputs = [], [], {}
    for unit in cohorts:
        dataset, batch = units[unit]
        train, test = split_paths(args.data, dataset, batch, archive[unit], author)
        source = read_cells(train, archive[unit], author)
        q = nominal_capacity(dataset, batch, author)
        models = {"kernel": MODELS, "extended": (*MODELS, *EXTENDED), "similarity": tuple(DONOR_CONFIGS),
                  "similarity_latent": (*DONOR_CONFIGS, *LATENT), "trend": controls, "robust": ()}[args.grid]
        plan, scores = select_unit(unit, source, q, author, args.base/unit, args.tabm/unit,
                                   priors[unit]["weights"], models, priors[unit]["span"], robust)
        plans.append(plan)
        trials.extend(scores)
        inputs[unit] = source, test, q
        print("OOF", plan, flush=True)
    (args.output/"selection.json").write_text(json.dumps(plans, indent=2)+"\n", encoding="utf8")
    pd.DataFrame(trials).to_csv(args.output/"validation.csv", index=False)
    scores = []
    per_cell = [] if followup else None
    for plan in plans:
        unit = plan["unit"]
        source, paths, q = inputs[unit]
        scores.extend(evaluate(plan, source, read_cells(paths, archive[unit], author), q, author,
                               args.base/unit, args.tabm/unit, previous[unit], priors[unit],
                               args.grid in ("similarity", "similarity_latent"), per_cell, controls))
        print("Evaluated", unit, flush=True)
    frame = pd.DataFrame(scores)
    if followup:
        def paired(data, role):
            return data[data.model == role].set_index(["unit", "seed"], verify_integrity=True)[MEASURES].sort_index()
        prior_frame = pd.read_csv(args.previous_run / "by_seed.csv")
        expected = paired(prior_frame[prior_frame.unit.isin(cohorts)], "challenger")
        actual = paired(frame, "current")
        if not actual.index.equals(expected.index):
            raise ValueError("Previous run used different groups or seeds")
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)
        cells = pd.concat(per_cell, ignore_index=True)
        cells.to_csv(args.output / "by_cell.csv", index=False)
        paired_intervals(cells, models=["challenger"], reference="current").to_csv(args.output / "intervals.csv", index=False)
    frame.to_csv(args.output/"by_seed.csv", index=False)
    current, new = [frame[frame.model == role].groupby("unit")[MEASURES].median() for role in ("current", "challenger")]
    summary = current.add_prefix("current_").join(new.add_prefix("new_")).loc[list(cohorts)]
    for m in MEASURES:
        summary["gain_pct_"+m] = 100 * (1-new[m]/current[m])
    summary["peng_rmse_pp"] = [paper[u]["peng_best_rmse_pp"] for u in summary.index]
    summary.to_csv(args.output/"comparison.csv")
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
