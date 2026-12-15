"""Paired cycle replay and validation-selected online calibration on XJTU-2C."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from benchmarks.peng_online_challenge import forecasts
from soh.peng.history import KEY, align, segments_for, smoothed
from soh.constants import PROJECT_ROOT, XJTU_PENG2026_COMMIT
from soh.cycle_data import verify_commit
from soh.peng.data import (
    WANG_DATA_COMMIT,
    article_archive,
    author_api,
    cell_rows,
    read_cells,
    source_folds,
    split_paths,
    targets,
)

UNIT = "XJTU-2C"
RESULTS = PROJECT_ROOT / "processed_results"


def trace(source, query, api, seed, context, prior, saved):
    cells, rows = cell_rows(query)
    truth = targets(query, 2.)
    index = pd.MultiIndex.from_arrays([cells, rows], names=KEY)
    frame = align(saved, index, truth).copy()
    missing = set(prior["weights"]).difference(frame)
    for name, pred in forecasts(source, query, 2., api, seed, missing, context).items():
        frame[name] = pred
    segments = segments_for(cells, rows)
    raw = sum(frame[k].to_numpy() * w for k, w in prior["weights"].items())
    # Peng normalizes on all source sensor rows, before sampling the labelled context.
    scaled = api.data.normalize_cells(source + query, "source", source_cells=source)
    def matrix(group):
        return np.concatenate([api.build_xy(scaled[c.cell_id], "history", "scaled200") for c in group])
    y = targets(source, 2.)
    x, labels = api.subsample(matrix(source), y, api.context_cap, seed)
    gbdt = api.models["gbdt"](x, labels, matrix(query), seed)
    result = pd.DataFrame(dict(cell=cells, original_row=rows, observed_cycle=np.concatenate(
        [np.arange(1, len(c.rows)+1) for c in query]), seed=seed, target=truth,
        ensemble=smoothed(raw, segments, prior["span"]), peng_gbdt=gbdt))
    for name in prior["weights"]:
        result[name] = smoothed(frame[name].to_numpy(),segments,prior["span"])
    np.testing.assert_allclose(result.ensemble, sum(result[k]*w for k,w in prior["weights"].items()), atol=1e-12, rtol=0)
    return result


def errors(df, prediction):
    err = 100 * (np.asarray(prediction) - df.target.to_numpy())
    return dict(n=len(err), rmse_pp=np.sqrt(np.mean(err**2)), mape_pct=np.mean(abs(err)/df.target),
                bias_pp=err.mean(), centered_rmse_pp=err.std())


def calibrated(frame, offset_pp, tau):
    age = frame.observed_cycle.to_numpy() - 1
    return frame.ensemble.to_numpy() + offset_pp / 100 * (-np.expm1(-age / tau))


def apply_rule(frame, rule, weights):
    if rule["kind"] == "offset":
        return calibrated(frame,rule["offset_pp"],rule["tau"])
    if rule["kind"] == "gbdt":
        return frame.peng_gbdt.to_numpy()
    name = rule["replaced"]
    remaining = (frame.ensemble - weights[name]*frame[name])/(1-weights[name])
    return ((1-rule["share"])*remaining + rule["share"]*frame.peng_gbdt).to_numpy()


def validate(oof, weights):
    cols = ["rmse_pp", "mape_pct"]
    def metrics(pred):
        items = [dict(fold=f.fold.iloc[0], **errors(f, pred[f.index])) for _, f in oof.groupby("cell")]
        return pd.DataFrame(items)
    base = metrics(oof.ensemble.to_numpy())
    trials = []
    rules = []
    for offset in (-1., -.5, -.25, 0., .25, .5, 1.):
        for tau in ((100,) if offset == 0 else (50, 150)):
            rules.append(dict(kind="offset",offset_pp=offset,tau=tau))
    rules.append(dict(kind="gbdt"))
    for name, weight in weights.items():
        for share in (weight, .25, .5):
            rules.append(dict(kind="replace", replaced=name, share=share))
    for rule in rules:
        m = metrics(apply_rule(oof,rule,weights))
        ratio = m[cols].mean() / base[cols].mean()
        by_fold = m.groupby("fold")[cols].mean() / base.groupby("fold")[cols].mean()
        trials.append(dict(**rule,rmse_pp=m.rmse_pp.mean(),mape_pct=m.mape_pct.mean(),
            folds_both_lower=int((by_fold<1).all(axis=1).sum()),
            both_lower=bool((ratio<1).all()), score=ratio.mean()))
    grid = pd.DataFrame(trials)
    eligible = grid[(grid.both_lower & (grid.folds_both_lower >= 2)) | (grid.offset_pp == 0)]
    selected = eligible.sort_values("score",kind="stable").index[0]
    return grid, rules[selected]


def plot_cycles(frame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scienceplots
    with plt.style.context(["science", "no-latex"]):
        fig, axes = plt.subplots(2,2,figsize=(10,5.5),sharex="col",layout="constrained")
        for j,(cell, part) in enumerate(frame.groupby("cell")):
            avg = part.groupby("original_row")[["target","ensemble","peng_gbdt","calibrated"]].median()*100
            if (part.groupby("original_row").target.nunique() != 1).any():
                raise ValueError("Cycle labels change across seeds")
            x = avg.index + 1
            axes[0,j].set_title(cell)
            axes[0,j].plot(x,avg.target,color="#343434",lw=1,label="Measured")
            for col,color,label in [("ensemble","#18768a","ReCharge"),("peng_gbdt","#c16a26","Peng GBDT"),
                                    ("calibrated","#7150a0","Calibrated")]:
                if col == "calibrated" and np.array_equal(avg[col],avg.ensemble):
                    continue
                axes[0,j].plot(x,avg[col],color=color,lw=.95,label=label)
                axes[1,j].plot(x,avg[col]-avg.target,color=color,lw=.95)
            axes[1,j].axhline(0,color="black",lw=.6)
            axes[1,j].set_xlabel("Charge record (CSV row + 1)")
        axes[0,0].set_ylabel("SoH (%)")
        axes[1,0].set_ylabel("Prediction minus measured (pp)")
        axes[0,0].legend(fontsize=8)
        fig.savefig(path,dpi=180)
        plt.close(fig)


def replay(args):
    verify_commit(args.author, XJTU_PENG2026_COMMIT)
    verify_commit(args.data.parent, WANG_DATA_COMMIT)
    api = author_api(args.author.resolve())
    archive = article_archive(args.author)[0][UNIT]
    train, test = split_paths(args.data, "XJTU", 0, archive, api)
    source, query = [read_cells(paths, archive, api) for paths in (train, test)]
    prior, = [p for p in json.loads((RESULTS/"peng_online_challenge/similarity_selection.json").read_bytes()) if p["unit"] == UNIT]
    base = args.base / UNIT
    saved = pd.read_csv(base/"oof_predictions.csv.gz")
    rs = []
    for i, ((tr, va), ctx) in enumerate(zip(source_folds(source), json.loads((base/"selection.json").read_bytes())["folds"], strict=True)):
        assert [c.cell_id for c in tr] == ctx["source"] and [c.cell_id for c in va] == ctx["valid"]
        sub = saved[saved.cell.isin(ctx["valid"])]
        rs.append(trace(tr, va, api, 0, ctx, prior, sub).assign(fold=i))
    oof = pd.concat(rs, ignore_index=True)
    oof.to_csv(args.output/"validation_cycles.csv.gz", index=False)
    grid, plan = validate(oof,prior["weights"])
    grid.to_csv(args.output/"validation_grid.csv", index=False)
    (args.output/"calibration.json").write_text(json.dumps(plan,indent=2)+"\n",encoding="utf8")
    saved = pd.read_csv(base/"test_predictions.csv.gz")
    contexts = json.loads((base/"contexts.json").read_bytes())
    # Restore the source order used by the published Peng evaluator before subsampling.
    assert [c.cell_id for c in source] == [k for k in archive["rows_kept"] if k not in archive["per_cell"]]
    res = pd.concat([trace(source, query, api, seed, contexts[str(seed)], prior, saved[saved.seed == seed])
                     for seed in range(5)], ignore_index=True)
    checks = {"ensemble": ("peng_online_challenge/similarity_by_seed.csv","model == 'challenger'"),
              "peng_gbdt": ("full_suite/peng_ml_by_seed.csv","model == 'gbdt' and view == 'history'")}
    for name,(path, where) in checks.items():
        prev = pd.read_csv(RESULTS/path).query(where)
        expected = prev[prev.unit == UNIT].set_index("seed").sort_index()
        scores = [dict(seed=seed, **errors(f,f[name])) for (seed,_),f in res.groupby(["seed","cell"])]
        actual = pd.DataFrame(scores).groupby("seed")[["rmse_pp","mape_pct"]].mean()
        np.testing.assert_allclose(actual, expected[["macro_rmse_pp","macro_mape_pct"]], rtol=0, atol=1e-7)
    res["calibrated"] = apply_rule(res,plan,prior["weights"])
    res.to_csv(args.output/"test_cycles.csv.gz", index=False)
    plot_cycles(res,args.output/"cycle_errors.png")
    diagnostics = []
    for (seed, cell), part in res.groupby(["seed","cell"]):
        windows = dict(all=part, first30=part.iloc[:30])
        for name, ids in zip(["early","middle","late"],np.array_split(np.arange(len(part)),3), strict=True):
            windows[name] = part.iloc[ids]
        for window,f in windows.items():
            for name in (*checks,"calibrated",*prior["weights"]):
                diagnostics.append(dict(seed=seed, cell=cell, window=window, model=name,
                    first_row=f.original_row.iloc[0], last_row=f.original_row.iloc[-1], **errors(f, f[name])))
    d = pd.DataFrame(diagnostics)
    d.to_csv(args.output/"phase_by_seed.csv",index=False)
    print("OOF selection:", plan)
    print(d[d.window=="all"].groupby(["model","seed"])[["rmse_pp","mape_pct"]].mean().groupby(level=0).median())
    print(d[d.model.isin(checks)].groupby(["cell","window","model"])[["rmse_pp","bias_pp","centered_rmse_pp"]].median().round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("author","data","base","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=2):
        replay(args)
