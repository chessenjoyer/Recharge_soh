"""Verify the mapping, audit coverage, and build the arrays used for the fixed experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from extract import ROOT, WINDOWS

RESULTS = ROOT / "results"
CACHE = ROOT / "cache"


def exact_matches(source, reference):
    tolerance = np.tile([1e-5, 1e-8, 1e-8], 2)
    raw = source[["cvi_s","cvi_mean","cvi_std","cc_s","cc_mean","cc_std"]].to_numpy()
    keys = reference[["CV charge time","current mean","current std","CC charge time","voltage mean","voltage std"]].to_numpy()
    ids = np.flatnonzero(np.isfinite(raw).all(axis=1))
    tree = cKDTree(raw[ids] / tolerance)
    matched = np.full(len(keys), -1)
    for row in np.flatnonzero(np.isfinite(keys).all(axis=1)):
        candidates = tree.query_ball_point(keys[row] / tolerance, r=1, p=np.inf)
        if len(candidates) == 1:
            matched[row] = ids[candidates[0]]
    used = matched[matched >= 0]
    if np.any(np.diff(used) <= 0):
        raise ValueError("Nonunique or nonmonotone raw row links")
    return matched


def load_data(artifacts):
    wang = artifacts / "article_sources/wang_pinn4soh_full/data/XJTU data"
    roster = artifacts / "article_sources/peng_srl_soh/results/battery/bexp60_strict_tabpfn_cpu.jsonl"
    archive = [json.loads(line) for line in roster.read_text().splitlines()]
    archive = [r for r in archive if r["unit"].startswith("XJTU-") and r["view"] == "raw" and r["seed"] == 0]
    raw_frames, maps, features = [], [], []
    sources = {"peng_roster_sha256":hashlib.sha256(roster.read_bytes()).hexdigest(),"cells":{}}
    # Require caches to match the currently installed extraction program.
    expected_code = hashlib.sha256((ROOT/"extract.py").read_bytes()+(ROOT/"read_mat.py").read_bytes()).hexdigest()
    for unit in archive:
        regime = unit["unit"].removeprefix("XJTU-")
        for cell, expected in unit["rows_kept"].items():
            split = "test" if cell in unit["per_cell"] else "development"
            tag = json.loads((CACHE/(cell+".json")).read_text())
            if tag["code_sha256"] != expected_code:
                raise ValueError(f"Stale extraction: {cell}")
            path = wang / (cell+".csv")
            sources["cells"][cell] = dict(**tag, wang_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            ref = pd.read_csv(path)
            raw = pd.read_csv(CACHE/(cell+".csv.gz")).assign(regime=regime, split=split)
            raw["diagnostic"] = raw.description.str.contains("test capacity", case=False)
            with np.load(CACHE/(cell+".npz"), allow_pickle=False) as store:
                curves = store["windows"]
            assert len(curves) == len(raw) and np.array_equal(raw.mat_index,np.arange(len(raw)))
            if np.isinf(curves).any():
                raise ValueError("Infinite signal")
            for k, view in enumerate(WINDOWS):
                raw[view] = np.isfinite(curves[:,k,:]).all(1)
                raw[view+"_s"] = curves[:,k,-2]
            raw_frames.append(raw)
            match = exact_matches(raw, ref)
            official = np.isfinite(ref.drop(columns="capacity")).all(axis=1)
            assert official.sum() == expected and np.flatnonzero(official)[0] == unit["first_record_index"][cell]
            valid = match >= 0
            if not valid.all():
                raise ValueError(f"Unmatched rows {cell}: {np.flatnonzero(~valid).tolist()}")
            target = ref.capacity.to_numpy()*50
            if not np.isfinite(target).all():
                raise ValueError("Non-finite Wang capacity")
            linked = raw.iloc[match].reset_index(drop=True).copy()
            linked["original_row"], linked["peng"], linked["target_pp"] = np.arange(len(ref)), official, target
            for src, dst in [("cvi","current"),("cc","voltage")]:
                for suffix in ("mean","std"):
                    linked[f"delta_{dst}_{suffix}"] = linked[f"{src}_{suffix}"]-ref[f"{dst} {suffix}"]
                linked[f"delta_{src}_s"] = linked[f"{src}_s"]-ref["CV charge time" if src=="cvi" else "CC charge time"]
            diag=raw[raw.diagnostic]
            linked["interpolated_diagnostic_ah"] = np.interp(match,diag.mat_index,diag.raw_discharge_ah) if len(diag)>1 else np.nan
            maps.append(linked)
            features.append(curves[match])
    panel, raw = pd.concat(maps, ignore_index=True), pd.concat(raw_frames, ignore_index=True)
    total = panel.groupby("split").cell.nunique().to_dict()
    assert total == {"development":42, "test":13} and len(archive)==6
    panel["common"] = panel.peng & panel[list(WINDOWS)].all(axis=1)
    # A wider full-reference filter would make the early and reference comparisons incomparable.
    assert (panel.common == (panel.peng & panel[["q10","q25","q50"]].all(axis=1))).all()
    assert not panel[["cell","original_row"]].duplicated().any()
    (RESULTS/"source_manifest.json").write_text(json.dumps(sources,indent=2),encoding="utf-8")
    keep = ["regime","cell","split","original_row","mat_index","peng","common","target_pp","raw_discharge_ah",
            "interpolated_diagnostic_ah","end", *WINDOWS, *[v+"_s" for v in WINDOWS], *[v+"_observed_s" for v in WINDOWS], *[c for c in panel if c.startswith("delta_")]]
    panel[keep].to_csv(RESULTS/"alignment.csv.gz",index=False)
    return raw, panel, np.concatenate(features)


def coverage(raw, panel):
    rows = []
    for scope, frame in [("raw",raw),("wang",panel),("peng",panel[panel.peng]),("common",panel[panel.common])]:
        for split, group in [("all",frame), *frame.groupby("split")]:
            for regime, sample in [("ALL",group), *group.groupby("regime")]:
                for view in WINDOWS:
                    subset = sample[sample[view]]
                    t = subset[view+"_observed_s"]
                    estimated = subset[view+"_s"]
                    ratio = t / subset.full_observed_s
                    rows.append(dict(scope=scope,split=split,regime=regime,window=view,total=len(sample),available=len(t),
                                     available_pct=100*len(t)/len(sample),cells_available=subset.cell.nunique(),
                                     time_median_s=t.median(),time_p10_s=t.quantile(.1),time_p90_s=t.quantile(.9),
                                     median_fraction_full=ratio.median(),estimated_time_median_s=estimated.median(),
                                     confirmation_lag_median_s=(t-estimated).median(),confirmation_lag_max_s=(t-estimated).max()))
    pd.DataFrame(rows).to_csv(RESULTS/"coverage.csv",index=False)
    raw.groupby(["regime","split","end"],as_index=False).size().to_csv(RESULTS/"raw_end_reasons.csv",index=False)
    per = []
    for regime, group in panel.groupby("regime"):
        diff = abs(group.raw_discharge_ah-group.target_pp/50)
        interp = abs(group.interpolated_diagnostic_ah-group.target_pp/50)
        per.append(dict(regime=regime,wang_rows=len(group),peng_rows=int(group.peng.sum()),
                        absolute_raw_discharge_diff_median_ah=diff.median(),absolute_raw_discharge_diff_max_ah=diff.max(),
                        raw_difference_le_1mah=int((diff<=.00100001).sum()), diagnostics_interpolation_rows=int(interp.notna().sum()),
                        difference_from_linear_diagnostic_interpolation_median_ah=interp.median() if interp.notna().any() else np.nan,
                        difference_from_linear_diagnostic_interpolation_max_ah=interp.max()))
    pd.DataFrame(per).to_csv(RESULTS/"target_audit.csv",index=False)
    raw.groupby(["regime","split"],as_index=False).agg(records=("cell","size"),diagnostic_records=("diagnostic","sum"),
        max_sample_gap_s=("max_gap_s","max"),max_internal_pause_s=("pause_s","max")).to_csv(RESULTS/"raw_conditions.csv",index=False)
    b1_path = ROOT.parents[1] / "processed_results/neural_benchmark/b1_charge_curves/charge_alignment.csv.gz"
    if b1_path.exists():
        older = pd.read_csv(b1_path)
        older["cell"] = older.cell.map(lambda s: Path(s).stem)
        check = panel[panel.regime.eq("2C")].merge(older, left_on=["cell","original_row"],right_on=["cell","cycle"],validate="one_to_one")
        audit = {"reference_rows":len(older),"joined":len(check),"agreement":int((check.mat_index_x==check.mat_index_y).sum())}
        (RESULTS/"b1_mapping_comparison.json").write_text(json.dumps(audit,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts",required=True,type=Path)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    raw, panel, curves = load_data(args.artifacts)
    coverage(raw,panel)
    np.save(CACHE/"matched.npy",curves,allow_pickle=False)
    print("Raw / Wang / Peng / common",len(raw),len(panel),panel.peng.sum(),panel.common.sum())


if __name__=="__main__":
    main()
