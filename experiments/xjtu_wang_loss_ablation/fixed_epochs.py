"""Compare data-only and full Wang at two fixed epochs on development batteries."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from experiments.xjtu_pooled.protocol import GROUPS, KEY
from experiments.xjtu_pooled_physics import paper_models
from experiments.xjtu_wang_loss_ablation.run import MODEL, PLAN_PATH, RESULTS, ROOT, pair_digest, plan_hash
from soh.cycle_data import verify_commit
from soh.metrics import pooled_scores
from soh.peng.data import author_api, read_cells


FIXED_PLAN_SHA = "9d681c41ed226c51678fd83394e820590de215a3886f1cec4b9c96a308ffad5a"


def trajectory(create, data, query, seed, coefficients, snapshot_epochs):
    torch.manual_seed(seed)
    model = create()
    model.alpha, model.beta = coefficients
    rng = torch.Generator().manual_seed(seed)
    forecasts = {}
    for epoch in range(1, max(snapshot_epochs) + 1):
        batches = torch.randperm(len(data[0]), generator=rng).split(paper_models.BATCH)
        model.train_one_epoch(epoch, (tuple(t[ix] for t in data) for ix in batches))
        model.scheduler.step()
        if epoch in snapshot_epochs:
            model.eval()
            with torch.inference_mode():
                forecasts[epoch] = torch.cat([model.solution_u(b) for b in query.split(512)]).flatten().numpy()
    return forecasts


def run(artifacts, primary_results=RESULTS):
    plan_text = (ROOT / "plan_fixed_epochs.json").read_text(encoding="utf-8")
    assert hashlib.sha256(plan_text.encode()).hexdigest() == FIXED_PLAN_SHA
    plan = json.loads(plan_text)
    assert plan_hash() == plan["primary_plan_lf_sha256"]
    primary = json.loads(PLAN_PATH.read_bytes())
    source_dir = artifacts.resolve() / "article_sources"
    peng, wang = source_dir / "peng_srl_soh", source_dir / "wang_pinn4soh_full"
    verify_commit(peng, primary["peng_commit"])
    create, commit = paper_models.load_model_factory(MODEL, wang)
    assert commit == primary["wang_commit"]
    api = author_api(peng)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    anchor = pd.read_csv(primary_results / "predictions_oof.csv.gz", float_precision="round_trip")
    assert len(anchor) == 17559 and anchor.cell.nunique() == 42
    assert set(anchor.seed) == {plan["seed"]} and not anchor.duplicated(KEY).any()
    rows_by_cell = anchor.groupby("cell").original_row.agg(["size", "min"])
    roster = {"rows_kept": rows_by_cell["size"].to_dict(), "first_record_index": rows_by_cell["min"].to_dict()}
    # Build paths from development cell IDs to avoid listing or reading test files.
    ids_by_group = anchor.groupby("group").cell.unique()
    cells = []
    for group in GROUPS:
        paths = [wang / "data/XJTU data" / (name + ".csv") for name in sorted(ids_by_group[group])]
        cells.extend(read_cells(paths, roster, api))
    for cell in cells:
        old_rows = anchor.loc[anchor.cell == cell.cell_id, "original_row"].sort_values()
        np.testing.assert_array_equal(cell.rows, old_rows)
    weight = primary["weights"][MODEL]
    other = anchor.blend_both - weight * anchor.wang_both
    for v in ("data", "direction", "dynamics"):
        np.testing.assert_allclose(other, anchor["blend_" + v] - weight * anchor["wang_" + v],
                                   atol=1e-14, rtol=0)
    anchor = anchor.assign(other=other).set_index(KEY, verify_integrity=True).sort_index()
    pieces, audit = [], []
    for fold in range(3):
        block = anchor[anchor.fold == fold]
        query_names = set(block.index.get_level_values("cell"))
        source = [c for c in cells if c.cell_id not in query_names]
        query = [c for c in cells if c.cell_id in query_names]
        assert len(query) == 14 and len(source) == 28
        data, q = paper_models.design(SimpleNamespace(api=api), source, query, plan["seed"])
        refit_hash = pair_digest(source, plan["seed"])
        group_of = {cell: group for group, names in ids_by_group.items() for cell in names}
        index = pd.MultiIndex.from_tuples([(group_of[c.cell_id], c.cell_id, int(r)) for c in query for r in c.rows], names=KEY)
        pd.testing.assert_index_equal(index.sort_values(), block.index)
        by_epoch = {epoch: block.loc[index, ["target", "fold", "seed"]].copy() for epoch in plan["epochs"]}
        for variant, coeff in plan["variants"].items():
            refit = json.loads((primary_results / "fits" / f"oof_f{fold}_{variant}.json").read_bytes())
            assert refit["refit_pairs_sha256"] == refit_hash
            assert refit["source"] == sorted(c.cell_id for c in source)
            assert refit["heldout"] == sorted(query_names)
            stop = refit["best_epoch"]
            assert stop <= max(plan["epochs"])
            forecasts = trajectory(create, data, q, plan["seed"], coeff, {*plan["epochs"], stop})
            np.testing.assert_array_equal(forecasts[stop], block.loc[index, "wang_" + variant].to_numpy("float32"))
            audit.append(dict(fold=fold, variant=variant, seed=plan["seed"], verified_archive_epoch=stop,
                              archive_float32_match=True, refit_pairs_sha256=refit_hash, development_sources=len(source),
                              development_query=len(query), plan_sha256=FIXED_PLAN_SHA))
            for epoch, frame in by_epoch.items():
                frame["wang_" + variant] = forecasts[epoch].astype(float)
                frame["blend_" + variant] = block.loc[index, "other"].to_numpy() + weight * forecasts[epoch].astype(float)
        pieces.extend(frame.assign(epochs=epoch) for epoch, frame in by_epoch.items())
        print(f"fold {fold}: both trajectories verified", flush=True)
    cycle = pd.concat(pieces).reset_index()
    assert len(cycle) == len(anchor)*2 and np.isfinite(cycle.select_dtypes("number")).all().all()
    out = primary_results / "fixed_epochs"
    out.mkdir(exist_ok=True)
    cycle.to_csv(out / "predictions_oof.csv.gz", index=False, float_format="%.17g", compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(audit).to_csv(out / "fit_audit.csv", index=False)
    scores = []
    for (fold, epoch, group, cell), rows in cycle.groupby(["fold", "epochs", "group", "cell"]):
        for end in ("wang", "blend"):
            rec = dict(fold=fold, epochs=epoch, group=group, cell=cell, endpoint=end, cycles=len(rows))
            for v in plan["variants"]:
                rec[v + "_rmse_pp"], rec[v + "_mape_pct"] = pooled_scores(rows.target, rows[end + "_" + v])
            for metric in ("rmse_pp", "mape_pct"):
                rec["delta_" + metric] = rec["both_" + metric] - rec["data_" + metric]
            scores.append(rec)
    scores = pd.DataFrame(scores)
    scores.to_csv(out / "by_cell.csv", index=False)
    metrics = [v + "_" + m for v in ("data", "both", "delta") for m in ("rmse_pp", "mape_pct")]
    scores.groupby(["epochs", "fold", "endpoint"])[metrics].mean().to_csv(out / "by_fold.csv")
    means = scores.groupby(["epochs", "endpoint"])[metrics].mean()
    means.to_csv(out / "summary.csv")
    print(means.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=RESULTS, help="Directory containing scored primary fits")
    args = parser.parse_args()
    run(args.artifacts, args.output)
