"""Fit blend weights and smoothing spans for similarity and sequence models on held-out validation cells."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.sequence_models import FAMILIES
from benchmarks.peng_online_challenge import forecasts
from soh.peng.history import align, segments_for, smoothed
from soh.blend_selection import freeze_blend, mix, validation_score
from soh.metrics import summarize
from soh.constants import PROCESSED_RESULTS
from soh.peng.data import (
    article_archive,
    author_api,
    cell_rows,
    nominal_capacity,
    read_cells,
    source_folds,
    split_paths,
    targets,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("sources","reference","tabm","run","output"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--first-run",type=Path)
    parser.add_argument("--units",nargs="+")
    args = parser.parse_args()
    author_dir = args.sources/"peng_srl_soh"
    author = author_api(author_dir.resolve())
    published = article_archive(author_dir)[0]
    groups = {unit:(ds,b) for unit,ds,b in author.data.FIT_UNITS}
    plans = json.loads((PROCESSED_RESULTS/"peng_online_challenge/similarity_selection.json").read_bytes())
    old_scores = pd.read_csv(PROCESSED_RESULTS/"peng_online_challenge/similarity_comparison.csv").set_index("unit")
    with threadpool_limits(limits=2):
        for prior in plans:
            unit = prior["unit"]
            if args.units and unit not in args.units:
                continue
            folder = args.output/unit
            folder.mkdir(exist_ok=True,parents=True)
            if (folder/"by_seed.csv").exists():
                continue
            base,initial = args.reference/unit,args.run/unit
            fits = args.first_run if unit=="XJTU-2C" and args.first_run else initial
            widths = json.loads((initial/"blend.json").read_bytes())["widths"]
            dataset,batch = groups[unit]
            p,q = split_paths(args.sources/"wang_pinn4soh_full/data",dataset,batch,published[unit],author)
            train = read_cells(p,published[unit],author)
            nominal = nominal_capacity(dataset,batch,author)
            ids,rows = cell_rows(train)
            y = targets(train,nominal)
            key = pd.MultiIndex.from_arrays([ids, rows],names=["cell","original_row"])
            oof = align(pd.read_csv(base/"oof_predictions.csv.gz"),key,y)
            t = align(pd.read_csv(args.tabm/unit/"oof.csv.gz"),key,y)
            tm = json.loads((args.tabm/unit/"source_refit.json").read_bytes())["tabm"]
            oof[tm] = t[tm]
            weights = prior["weights"]
            missing = set(weights)-set(oof)
            folds = json.loads((base/"selection.json").read_bytes())["folds"]
            for (source,valid), expected in zip(source_folds(train),folds,strict=True):
                for k,v in forecasts(source,valid,nominal,author,0,missing,expected).items():
                    oof.loc[pd.MultiIndex.from_arrays(cell_rows(valid),names=key.names),k] = v
            for f in FAMILIES:
                oof[f] = np.load(fits/f"{f}_{widths[f]}_oof.npy")
            pool = sorted(set(weights)|set(FAMILIES))
            segments = segments_for(ids,rows)
            candidates = []
            for span in sorted({1,prior["span"]}):
                transformed = oof[pool].apply(lambda col:smoothed(col.to_numpy(),segments,span)).reset_index()
                transformed["target"] = y
                proposed,_,_ = freeze_blend(transformed,pool,weights,{f:1/len(FAMILIES) for f in FAMILIES},tm)
                candidates.append((validation_score(ids,y,mix(transformed,proposed)),span,proposed))
            _,span,chosen = min(candidates,key=lambda item:item[0])
            (folder/"blend.json").write_text(json.dumps(dict(weights=chosen,widths=widths,span=span,incumbent=weights,
                                                             incumbent_span=prior["span"]),indent=2)+"\n",encoding="utf8")
            test = read_cells(q,published[unit],author)
            ids,rows = cell_rows(test)
            y = targets(test,nominal)
            key = pd.MultiIndex.from_arrays([ids,rows],names=key.names)
            segments = segments_for(ids,rows)
            all_old = pd.read_csv(base/"test_predictions.csv.gz")
            all_tab = pd.read_csv(args.tabm/unit/"test_predictions.csv.gz")
            all_nn = pd.read_csv(initial/"test_predictions.csv.gz")
            contexts = json.loads((base/"contexts.json").read_bytes())
            scores = []
            for seed in range(5):
                table = align(all_old[all_old.seed==seed],key,y)
                table[tm] = align(all_tab[all_tab.seed==seed],key,y).tabm
                table[list(FAMILIES)] = align(all_nn[all_nn.seed==seed],key,y)[list(FAMILIES)]
                for k,v in forecasts(train,test,nominal,author,seed,missing,contexts[str(seed)]).items():
                    table[k] = v
                for name,w,s in (("incumbent",weights,prior["span"]),("selected",chosen,span)):
                    m,_ = summarize(ids,y,smoothed(mix(table,w),segments,s))
                    scores.append(dict(unit=unit,seed=seed,model=name,**m))
            result = pd.DataFrame(scores)
            current = result[result.model=="incumbent"]
            for metric in ("macro_rmse_pp","macro_mape_pct"):
                np.testing.assert_allclose(current[metric].median(),old_scores.at[unit,"new_"+metric],atol=1e-6,rtol=0)
            result.to_csv(folder/"by_seed.csv",index=False)
            print("Completed follow-up",unit,flush=True)


if __name__=="__main__":
    main()
