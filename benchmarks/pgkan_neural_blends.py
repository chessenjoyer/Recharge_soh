"""Fit causal windows and reselect the ensemble on each of Zhao's four battery splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.sequence_models import (
    FAMILIES,
    WindowFold,
    fit_window_model,
    indices_for_context,
    search_widths,
    trailing_windows,
)
from soh.blend_selection import blend_with_incumbent, mix
from soh.metrics import summarize
from soh.constants import PGKAN_DATASETS, TABLE71_BLENDS_NAMES, SoHArchitecture
from soh.cycle_data import InputScaler, cohort_files, online_cycles as data_for
from soh.pgkan_protocol import protocol
from soh.soh_models import fit_model, load_model, pinned_kan, predict_model


def window_fold(x, y, ids, cycles, q, query_ids):
    cols = np.r_[np.arange(16),x.shape[1]-1]
    return WindowFold(trailing_windows(x[:, cols], ids), y, ids, cycles, indices_for_context(y),
                      trailing_windows(q[:, cols], query_ids))


def evaluate(args, group, kan):
    folder = args.output/group
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/"test.csv").exists():
        return
    base = (args.baseline if group in ("XJTU","TJU") and not args.liu_checkpoint else args.shared)/group/"online"
    if args.liu_checkpoint:
        dev_paths, test_paths, rating = cohort_files(group,args.source)
        net = {"development_cells":[p.relative_to(args.source/"Data").as_posix() for p in dev_paths],
               "test_cells":[p.relative_to(args.source/"Data").as_posix() for p in test_paths],"test_nominal_capacity":rating}
    else:
        origin, net = protocol(args.originals,group,require_scores=True)
    plan = json.loads((base/"selection.json").read_bytes())
    source_names, test_names = net["development_cells"], net["test_cells"]
    if set(plan["test_cells"])!=set(test_names) or set(source_names)&set(test_names):
        raise ValueError("Different PGKAN holdout")
    members = plan["blend"]["members"]
    incumbent = {k:m["weight"] for k,m in members.items()}
    x,y,ids,cycles = data_for(source_names,args.source,net["test_nominal_capacity"])
    old = pd.DataFrame(dict(cell=ids,cycle=cycles,target=y))
    folds = []
    for part in plan["validation_folds"]:
        fit,val = (np.isin(ids,part[key]) for key in ("train_cells","validation_cells"))
        if set(part["train_cells"])|set(part["validation_cells"]) != set(source_names) or not np.all(fit^val):
            raise ValueError("Different PGKAN source fold")
        scaler = InputScaler.fit(x[fit],"online")
        xf,xv = scaler.transform(x[fit]),scaler.transform(x[val])
        folds.append((val,window_fold(xf,y[fit],ids[fit],cycles[fit],xv,ids[val])))
        for name,member in members.items():
            model = fit_model(SoHArchitecture(**member["architecture"]),xf,y[fit],ids[fit],
                              epochs=plan["training_epochs"],seed=plan["refit_seed"],device="cpu",kan=kan)
            old.loc[val,name] = predict_model(model,xv)
    neural = search_widths(folds, ids, y, kan, output_dir=folder, device=args.device)
    del folds
    for f in FAMILIES:
        old[f] = np.load(folder/f"{f}_{neural['widths'][f]}_oof.npy")
    chosen,strategy = blend_with_incumbent(old,[*members,*FAMILIES],incumbent)
    spec = dict(widths=neural["widths"],incumbent=incumbent,weights=chosen,selection=strategy)
    (folder/"blend.json").write_text(json.dumps(spec,indent=2)+"\n",encoding="utf8")
    raw,truth,test_ids,test_cycles = data_for(test_names,args.source,net["test_nominal_capacity"])
    with np.load(base/"scaler.npz") as scaler:
        transform = InputScaler(scaler["lower"],scaler["span"],scaler["median"],"online")
    query = transform.transform(raw)
    fold = window_fold(transform.transform(x),y,ids,cycles,query,test_ids)
    frame = pd.DataFrame(dict(cell=test_ids,cycle=test_cycles,target=truth))
    for name,member in members.items():
        model_dir = base if plan["model"]==name else base/"members"/name
        model = load_model(model_dir,member,query.shape[1],kan)
        frame[name] = predict_model(model,query)
    for f in FAMILIES:
        frame[f] = fit_window_model(f,neural["widths"][f],fold,kan,args.device,0)
    frame["incumbent"] = mix(frame,incumbent)
    frame["selected"] = mix(frame,chosen)
    frame["equal_neural"] = frame[list(FAMILIES)].mean(axis=1)
    key = ["cell","cycle"]
    released = pd.read_csv(base/"blend_test_predictions.csv").set_index(key).sort_index()
    local = frame.set_index(key).sort_index()
    if not released.index.equals(local.index):
        raise ValueError("Test rows differ from the previous blend")
    np.testing.assert_allclose(local.incumbent,released.prediction,atol=2e-6,rtol=0)
    if args.liu_checkpoint:
        checkpoint = pd.read_csv(args.liu_checkpoint)
        author = checkpoint.loc[checkpoint.label==group,["cell","cycle","target","raw"]].rename(columns={"raw":"prediction"})
    else:
        author = pd.read_csv(origin/"predictions.csv.gz")
    matched = author.merge(frame,on=key,how="left",validate="one_to_one",suffixes=("_author",""))
    np.testing.assert_allclose(matched.target_author,matched.target,atol=2.5e-7,rtol=0)
    matched.to_csv(folder/"predictions.csv.gz",index=False)
    scores = []
    for name in [*FAMILIES,"incumbent","selected","equal_neural","prediction"]:
        metrics,_ = summarize(matched.cell.to_numpy(),matched.target_author.to_numpy(),matched[name].to_numpy())
        scores.append(dict(group=group,model=name,**metrics))
    pd.DataFrame(scores).to_csv(folder/"test.csv",index=False)
    print("Completed", "Liu" if args.liu_checkpoint else "PGKAN", group, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","shared","output"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--originals",nargs="+",type=Path)
    parser.add_argument("--liu-checkpoint",type=Path)
    parser.add_argument("--groups",nargs="+")
    parser.add_argument("--device",default="cuda")
    args = parser.parse_args()
    available = TABLE71_BLENDS_NAMES if args.liu_checkpoint else PGKAN_DATASETS
    args.groups = args.groups or available
    if set(args.groups)-set(available) or (not args.liu_checkpoint and (not args.baseline or not args.originals)):
        parser.error("Specify valid groups and both --baseline and --originals for PGKAN")
    args.source = args.source.resolve()
    torch.set_num_threads(2)
    kan = pinned_kan(args.source)
    with threadpool_limits(limits=2):
        for group in args.groups:
            print("Starting", "Liu" if args.liu_checkpoint else "PGKAN",group,flush=True)
            evaluate(args,group,kan)


if __name__=="__main__":
    main()
