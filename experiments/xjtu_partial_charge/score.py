"""Three development folds and the locked battery holdout using identical models and keys."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import catboost
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from extract import ROOT, WINDOWS
from prepare import RESULTS, CACHE


def fit_predict(model, x, y, cells, test):
    _, inverse, counts = np.unique(cells,return_inverse=True,return_counts=True)
    weights = len(y) / (len(counts)*counts[inverse])
    if model == "Ridge":
        # Fixed Q and the initial elapsed time can be constant. Weighted floating
        # point variance on a constant may otherwise round below zero.
        variable = np.ptp(x, axis=0) > 0
        x, test = x[:,variable], test[:,variable]
        normal = StandardScaler().fit(x,sample_weight=weights)
        est = Ridge(alpha=10,solver="svd").fit(normal.transform(x),y,sample_weight=weights)
        return est.predict(normal.transform(test))
    est = CatBoostRegressor(iterations=250,depth=5,learning_rate=.06,loss_function="RMSE",
                            random_seed=42,thread_count=2,verbose=False,allow_writing_files=False)
    return est.fit(x,y,sample_weight=weights).predict(test)


def predict(panel, matrix, training, query, split, fold):
    if set(panel.cell[training]) & set(panel.cell[query]):
        raise AssertionError("Training battery in query")
    rows = []
    train = panel[training]
    regime_mean = train.groupby(["regime","cell"]).target_pp.mean().groupby("regime").mean()
    for i,window in enumerate(WINDOWS):
        mask = query & panel[window]
        out = panel.loc[mask,["regime","cell","original_row","mat_index","common","target_pp"]].copy()
        out["split"],out["fold"],out["window"] = split,fold,window
        x,xt = matrix[training,i,:].astype(float),matrix[mask,i,:].astype(float)
        assert np.isfinite(x).all() and np.isfinite(xt).all()
        for model in ["RegimeMean","Ridge","CatBoost"]:
            pred = out.regime.map(regime_mean) if model=="RegimeMean" else fit_predict(
                model,x,train.target_pp.to_numpy(),train.cell.to_numpy(),xt)
            rows.append(out.assign(model=model,prediction_pp=np.asarray(pred)))
    return pd.concat(rows,ignore_index=True)


def summarize(preds):
    tables, detail = [], []
    for cohort, frame in [("common",preds[preds.common]),("reachable",preds)]:
        frame = frame.copy()
        error = frame.prediction_pp - frame.target_pp
        frame["mae_pp"],frame["mse"],frame["mape_pct"] = abs(error),error**2,100*abs(error)/frame.target_pp
        keys = ["split","window","model"]
        cells = frame.groupby([*keys,"regime","cell"],as_index=False).agg(
            mae_pp=("mae_pp","mean"),mse=("mse","mean"),mape_pct=("mape_pct","mean"),rows=("cell","size"))
        cells["rmse_pp"] = np.sqrt(cells.mse)
        detail.append(cells.assign(cohort=cohort))
        for regime, sample in [("ALL",cells),*cells.groupby("regime")]:
            for (split,window,model),g in sample.groupby(keys):
                tables.append(dict(cohort=cohort,split=split,regime=regime,window=window,model=model,cells=len(g),
                    rows=g.rows.sum(),macro_rmse_pp=g.rmse_pp.mean(),macro_mae_pp=g.mae_pp.mean(),
                    macro_mape_pct=g.mape_pct.mean(),pooled_rmse_pp=np.sqrt(np.average(g.mse,weights=g.rows))))
    pd.DataFrame(tables).to_csv(RESULTS/"metrics.csv",index=False)
    pd.concat(detail,ignore_index=True).to_csv(RESULTS/"by_cell.csv",index=False)


def main():
    panel = pd.read_csv(RESULTS/"alignment.csv.gz")
    matrix = np.load(CACHE/"matched.npy",mmap_mode="r")
    rng = np.random.default_rng(42)
    roster = panel[["regime","cell","split"]].drop_duplicates().sort_values(["regime","cell"]).copy()
    roster["fold"] = -1
    for _,g in roster[roster.split.eq("development")].groupby("regime"):
        ind = rng.permutation(g.index)
        roster.loc[ind,"fold"] = np.arange(len(ind))%3
    roster.to_csv(RESULTS/"roster.csv",index=False)
    spec = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ["PLAN.md","extract.py","prepare.py","read_mat.py","score.py"]}
    versions = {"numpy":np.__version__,"pandas":pd.__version__,"scikit-learn":sklearn.__version__,
                "catboost":catboost.__version__}
    lock = dict(file_sha256=spec,versions=versions,nominal_ah=2,fold_seed=42,fit_rows="common complete cycles; equal cell weights",
                ridge={"alpha":10,"solver":"svd"},catboost={"iterations":250,"depth":5,"learning_rate":.06,"seed":42})
    (RESULTS/"run_spec.json").write_text(json.dumps(lock,indent=2))
    dev = panel.split.eq("development")
    folds = panel.cell.map(roster.set_index("cell").fold)
    pred = []
    with threadpool_limits(1):
        for k in range(3):
            piece = predict(panel,matrix,dev & panel.common & folds.ne(k),
                dev & panel.peng & folds.eq(k),"development_oof",k)
            pred.append(piece)
            print("Finished dev fold",k, flush=True)
        chunk = predict(panel,matrix,dev & panel.common,~dev & panel.peng,"test",-1)
        pred.append(chunk)
        print("Finished fixed test",flush=True)
    preds = pd.concat(pred,ignore_index=True)
    assert not preds.duplicated(["split","window","model","cell","original_row"]).any()
    assert len(preds[preds.common]) == int(panel.common.sum())*len(WINDOWS)*3
    preds.to_csv(RESULTS/"predictions.csv.gz",index=False,float_format="%.11g")
    summarize(preds)


if __name__=="__main__":
    main()
