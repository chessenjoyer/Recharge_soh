"""Capacity search on Yohannes' validation cells, before and after the current charge."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from soh.sequence_models import (
    FAMILIES,
    WindowFold,
    fit_window_model,
    indices_for_context,
    search_widths,
    trailing_windows,
)
from soh.blend_selection import blend_with_incumbent, mix
from soh.constants import PROCESSED_RESULTS
from soh.soh_models import pinned_kan
from soh.yohannes.chemistry_data import FOLDERS, build_split
from soh.yohannes.chemistry_models import scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sources","reference","refit","output"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--groups",nargs="+",choices=FOLDERS)
    parser.add_argument("--reference-metrics",type=Path,default=PROCESSED_RESULTS/"yohannes_chemistries/refit_blend.csv")
    parser.add_argument("--device",default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    author = (args.sources/"yohannes_pi_ekan").resolve()
    sys.path.insert(0,str(author))
    from dataloader import dataloader
    from model.pi_ekan import PIEfficientKAN
    kan = pinned_kan(args.sources/"pikan")
    references = pd.read_csv(args.reference_metrics).set_index(["dataset","mode"])
    for group in args.groups or FOLDERS:
        author_model = PIEfficientKAN([8,20,1]).eval()
        author_model.load_state_dict(torch.load(args.refit/group/"solution_u.pth",map_location="cpu",weights_only=True))
        for mode in ("online","after_charge"):
            folder = args.output/group/mode
            if (folder/"test.csv").exists():
                continue
            folder.mkdir(exist_ok=True,parents=True)
            x, meta, _ = build_split(author,group,mode,dataloader)
            print("Starting",group,mode,flush=True)
            def assemble(part):
                train = meta["train"]
                y = train.target.to_numpy()
                features = np.r_[np.arange(7), x["train"].shape[1]-1]
                windows = [trailing_windows(x[k][:,features],meta[k].cell.to_numpy()) for k in ("train",part)]
                return WindowFold(windows[0], y, train.cell.to_numpy(), train.cycle.to_numpy(),
                                  indices_for_context(y), windows[1])
            def previous(part):
                stem = args.reference/"blend_inputs"/f"{group}_{mode}_{part}"
                frame = pd.read_csv(str(stem)+".csv.gz")
                if not meta[part][["cell","cycle"]].reset_index(drop=True).equals(frame[["cell","cycle"]]):
                    raise ValueError("Misaligned source rows")
                np.testing.assert_allclose(frame.target,meta[part].target,atol=np.finfo(np.float32).eps,rtol=0)
                with torch.inference_mode():
                    ax = torch.from_numpy(np.load(str(stem)+".npy"))
                    frame["IAW-PI-EKAN"] = torch.cat([author_model(c) for c in ax.split(512)]).numpy().ravel()
                return frame
            valid = previous("valid")
            pool = [k for k in valid if k not in ("cell","cycle","target")]
            validation_fold = (np.ones(len(valid), dtype=bool), assemble("valid"))
            shape = search_widths([validation_fold], valid.cell.to_numpy(), valid.target.to_numpy(), kan,
                                  output_dir=folder, device=args.device)
            for f in FAMILIES:
                valid[f] = np.load(folder/f"{f}_{shape['widths'][f]}_oof.npy")
            ref = references.loc[group,mode]
            incumbent = json.loads(ref.weights)
            chosen,strategy = blend_with_incumbent(valid,[*pool,*FAMILIES],incumbent)
            plan = dict(widths=shape["widths"],incumbent=incumbent,weights=chosen,selection=strategy)
            (folder/"blend.json").write_text(json.dumps(plan,indent=2)+"\n",encoding="utf8")
            frame = previous("test")
            fold = assemble("test")
            for f in FAMILIES:
                frame[f] = fit_window_model(f,shape["widths"][f],fold,kan,args.device,0)
            frame["selected"] = mix(frame,chosen)
            frame["incumbent"] = mix(frame,incumbent)
            prior = scores(frame.target,frame.incumbent)
            np.testing.assert_allclose([prior["rmse_pp"],prior["mape_pct"]],[ref.rmse_pp,ref.mape_pct],rtol=0,atol=3e-5)
            frame.to_csv(folder/"predictions.csv.gz",index=False)
            summary = [dict(dataset=group,mode=mode,model=k,**scores(frame.target,frame[k]))
                       for k in [*FAMILIES,"incumbent","selected"]]
            pd.DataFrame(summary).to_csv(folder/"test.csv",index=False)
            print("Completed",group,mode,flush=True)


if __name__ == "__main__":
    main()
