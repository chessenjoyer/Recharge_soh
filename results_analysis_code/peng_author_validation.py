"""Score the fixed Peng Table 10 recipes on ReCharge's cell-disjoint validation folds."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from soh.constants import PROCESSED_RESULTS, TABPFN_ESTIMATORS, TABPFN_V3_SHA256, XJTU_PENG2026_COMMIT
from soh.cycle_data import sha256
from soh.metrics import pooled_scores, summarize
from soh.peng.data import (WANG_DATA_COMMIT, article_archive, cell_rows, source_folds,
                           targets, training_context)
from soh.peng.history import align
from soh.peng.run_data import load_groups, row_index
from soh.peng.tuned_models import Trial, predict_trial


def validation(group, method, checkpoint, protocol):
    family, view = method.split()
    cached = family == "TabPFN" and view in ("raw", "history")
    key = row_index(group.train)
    truth = targets(group.train, group.nominal)
    reference = align(pd.read_csv(group.reference / "oof_predictions.csv.gz"), key, truth)
    name = "tabpfn_" + view
    settings = dict(n_estimators=TABPFN_ESTIMATORS, chunk=256)
    if cached:
        trial, = [t for t in protocol["trials"] if t["name"] == name]
        if trial["params"] != settings or trial["view"] != "peng_" + view:
            raise ValueError(f"{group.name}: cached TabPFN recipe differs from the reference refit")
    heldout = set(group.roster["per_cell"])
    covered = []
    predictions = []
    api = group.api
    for (source, query), fold in zip(source_folds(group.train), group.folds, strict=True):
        src, val = [c.cell_id for c in source], [c.cell_id for c in query]
        if src != fold["source"] or val != fold["valid"] or set(src) & set(val) or heldout.intersection(src + val):
            raise ValueError(f"{group.name}: inconsistent source, validation or test cell IDs")
        observed = row_index(query)
        covered.extend(val)
        labels = targets(source, group.nominal)
        context, _ = training_context(api, labels, 0, fold)
        if cached:
            forecast = reference.loc[observed, name].to_numpy()
        else:
            scaled = api.data.normalize_cells(source + query, "source", source_cells=source)
            def matrix(cells):
                return np.concatenate([api.build_xy(scaled[c.cell_id], view, "scaled200") for c in cells])
            x = matrix(source)[context]
            if family == "GBDT":
                forecast = api.models["gbdt"](x, labels[context], matrix(query), 0)
            elif family == "TabPFN":
                trial = Trial(name, "tabpfn", "peng_" + view, settings)
                args = SimpleNamespace(device=protocol["device"], checkpoint=checkpoint)
                cells, rows = cell_rows(source)
                forecast = predict_trial(trial, x, labels[context], cells[context], rows[context], matrix(query), 0, args, None)
            else:
                raise ValueError(f"Unknown Peng method: {method}")
        predictions.append(pd.Series(forecast, index=observed))
    if sorted(covered) != sorted(c.cell_id for c in group.train):
        raise ValueError(f"{group.name}: validation folds do not partition development batteries")
    prediction = pd.concat(predictions, verify_integrity=True).loc[key]
    metrics, _ = summarize(key.get_level_values("cell").to_numpy(), truth, prediction.to_numpy())
    if cached:
        archived = pd.read_csv(group.reference / "oof_scores.csv").set_index("model").loc[name]
        for field in ("macro_rmse_pp", "macro_mape_pct"):
            np.testing.assert_allclose(metrics[field], archived[field], atol=2e-6, rtol=0)
    rmse, mape = pooled_scores(truth, prediction)
    return dict(group=group.name, author_val_rmse=rmse, author_val_mape=mape,
                model=method, validation_rows=len(key), validation_cells=len(covered), seed=0,
                source="cached OOF" if cached else "fresh fold refits", validation_scope="ReCharge whole-cell OOF, pooled cycles; Table 10 recipe",
                fold_context_sha256="|".join(f["sample_sha256"] for f in group.folds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "selections/peng_author_validation.csv")
    args = parser.parse_args()
    root = args.artifacts.resolve()
    protocol = json.loads((root / "soh_peng_full_20261201/protocol.json").read_bytes())
    checkpoint = root / "article_sources/tabpfn_v3/tabpfn-v3-regressor-v3_default.ckpt"
    if (sha256(checkpoint) != protocol["checkpoint_sha256"] or protocol["checkpoint_sha256"] != TABPFN_V3_SHA256
            or protocol["selection_seed"] != 0 or protocol["folds"] != 3 or protocol["context_cap"] != 2048
            or protocol["peng_commit"] != XJTU_PENG2026_COMMIT or protocol["wang_commit"] != WANG_DATA_COMMIT):
        raise ValueError("Wrong validation context, upstream version or TabPFN weights")
    paper = article_archive(root / "article_sources/peng_srl_soh")[1]
    published = pd.read_csv(PROCESSED_RESULTS / "full_suite/peng_article_refit.csv").set_index("unit", verify_integrity=True)
    rows = []
    with threadpool_limits(limits=protocol["threads"]):
        for group in load_groups(root):
            method = published.at[group.name, "paper_model"]
            if method != paper[group.name]["peng_best_model"]:
                raise ValueError(f"Different published recipe in {group.name}")
            rows.append(validation(group, method, checkpoint, protocol))
            print(f"{group.name}: {method}", flush=True)
    if len(rows) != 11 or len({r["group"] for r in rows}) != 11:
        raise ValueError("Incomplete Peng validation")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
