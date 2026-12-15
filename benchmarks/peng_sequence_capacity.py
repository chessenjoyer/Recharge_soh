"""Source-battery validation of wider KANs and sequence encoders on XJTU-2C."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from soh.metrics import summarize
from soh.causal_capacity import charge_views
from soh.blend_selection import cell_bagged_weights
from soh.constants import PROCESSED_RESULTS, SoHArchitecture
from soh.peng.data import (
    article_archive,
    author_api,
    cell_rows,
    read_cells,
    source_bounds,
    source_folds,
    split_paths,
    targets,
    training_context,
)
from soh.sequence_models import EPOCHS, WINDOW, SequenceRegressor, fit_sequence, trailing_windows
from soh.soh_models import fit_model, pinned_kan, predict_model


SEED = 0


def candidates(x, cells, cycles, labels, indices, query, query_ids, device, kan, seed):
    windows = trailing_windows(x, cells)
    query_windows = trailing_windows(query, query_ids)
    for family in ("lstm", "gru", "transformer"):
        predictions, count = fit_sequence(family, 48, windows, labels, cells, indices, query_windows, device, seed)
        yield f"{family}_48", predictions, count
    for width in (48, 96):
        for physics in (False, True):
            config = SoHArchitecture("kan", width, 2, .03 if physics else 0., .3 if physics else 0.)
            model = fit_model(config, x[indices], labels[indices], cells[indices], cycles=cycles[indices],
                              epochs=EPOCHS, seed=seed, device=device, kan=kan)
            yield f"kan_{width}x2_{'pi' if physics else 'data'}", predict_model(model, query), sum(p.numel() for p in model.parameters())


def evaluate_test(args, train, test_paths, archive, author, kan, locked, ref):
    oof = pd.read_csv(args.output / "oof.csv.gz")
    keys = ["cell", "original_row"]
    incumbent = next(p["cell_bagged"] for p in json.loads((PROCESSED_RESULTS / "peng_tabm/weights.json").read_bytes())
                     if p["unit"] == "XJTU-2C")
    extra = [c for c in oof if c not in ref]
    fit_rows = ref[keys + ["target", *incumbent]].merge(oof[keys + extra], on=keys, validate="one_to_one")
    if len(fit_rows) != len(ref) or len(oof) != len(ref) or len(extra) != 7:
        raise ValueError("Unexpected validation coverage")
    columns = sorted([*incumbent, *extra])
    weights = cell_bagged_weights(fit_rows[columns], fit_rows.target, fit_rows.cell)
    selected = {name: float(w) for name, w in zip(columns, weights, strict=True) if w > 0}
    lock = args.output / "weights.json"
    plan = dict(incumbent=incumbent, challenger=selected, candidates=columns)
    if lock.exists() and json.loads(lock.read_bytes()) != plan:
        raise ValueError("Stored blend differs from this validation run. Use a new output folder.")
    lock.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf8")
    test = read_cells(test_paths, archive, author)
    if [c.cell_id for c in test] != locked["test_cells"]:
        raise ValueError("Test cell roster differs")
    if {c.cell_id for c in train} & {c.cell_id for c in test}:
        raise ValueError("Training and test batteries overlap")
    bounds = source_bounds(train)
    x, query = [charge_views(cells, *bounds)["raw"] for cells in (train, test)]
    cells, cycles = cell_rows(train)
    query_ids, query_rows = cell_rows(test)
    labels, truth = [targets(group, 2.) for group in (train, test)]
    contexts = json.loads((args.reference / "contexts.json").read_bytes())
    reference_test = pd.read_csv(args.reference / "test_predictions.csv.gz")
    results, by_cell = [], []
    for seed in range(5):
        indices, _ = training_context(author, labels, seed, contexts[str(seed)])
        frame = reference_test.loc[reference_test.seed == seed].copy()
        np.testing.assert_array_equal(frame.cell, query_ids)
        np.testing.assert_array_equal(frame.original_row, query_rows)
        np.testing.assert_allclose(frame.target, truth, atol=1e-8, rtol=0)
        for key, prediction, _ in candidates(x, cells, cycles, labels, indices, query, query_ids, args.device, kan, seed):
            frame[key] = prediction
        # The original test archive contains the compact data-only control. Refit its physics counterpart.
        compact = fit_model(SoHArchitecture("kan", 24, 2, .03, .3), x[indices], labels[indices],
                            cells[indices], cycles=cycles[indices], epochs=EPOCHS, seed=seed, device=args.device, kan=kan)
        frame["kan_24x2_pi"] = predict_model(compact, query)
        for key, mix in (("incumbent", incumbent), ("challenger", selected)):
            frame[key] = sum(frame[k] * w for k, w in mix.items())
        for key in [*extra, "kan_24x2_data", "kan_24x2_pi", "tabpfn_history", "tabpfn_raw", "incumbent", "challenger"]:
            metrics, detail = summarize(query_ids, truth, frame[key].to_numpy())
            results.append(dict(model=key, seed=seed, **metrics))
            by_cell.append(detail.assign(model=key, seed=seed))
        print(f"Scored test context {seed}", flush=True)
    result = pd.DataFrame(results)
    result.to_csv(args.output / "test_by_seed.csv", index=False)
    pd.concat(by_cell).to_csv(args.output / "test_by_battery.csv", index=False)
    summary = result.groupby("model")[["macro_rmse_pp", "macro_mape_pct"]].median().sort_values("macro_rmse_pp")
    summary.to_csv(args.output / "test.csv")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("sources", "reference", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--test", action="store_true", help="Freeze weights from saved validation predictions, then score all five contexts.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    author_dir = args.sources / "peng_srl_soh"
    author = author_api(author_dir.resolve())
    archive = article_archive(author_dir)[0]["XJTU-2C"]
    data = args.sources / "wang_pinn4soh_full/data"
    paths, test_paths = split_paths(data, "XJTU", 0, archive, author)
    train = read_cells(paths, archive, author)
    kan = pinned_kan(args.sources / "pikan")
    locked = json.loads((args.reference / "selection.json").read_bytes())
    ref = pd.read_csv(args.reference / "oof_predictions.csv.gz")
    ids, rows = cell_rows(train)
    y = targets(train, 2.)
    np.testing.assert_array_equal(ref.cell, ids)
    np.testing.assert_array_equal(ref.original_row, rows)
    np.testing.assert_allclose(ref.target, y, atol=1e-8, rtol=0)
    if args.test:
        evaluate_test(args, train, test_paths, archive, author, kan, locked, ref)
        return
    names = ["kan_24x2_data", "kan_24x2_pi", "tabpfn_raw", "tabpfn_history"]
    pred = ref[["cell", "original_row", "target", *names]].copy()
    parameters = {"kan_24x2_data": 10080, "kan_24x2_pi": 18480, "tabpfn_raw": 58274944, "tabpfn_history": 58274944}
    for fold, ((source, valid), expected) in enumerate(zip(source_folds(train), locked["folds"], strict=True)):
        for group, label in ((source, "source"), (valid, "valid")):
            assert [cell.cell_id for cell in group] == expected[label]
        bounds = source_bounds(source)
        x, query = [charge_views(group, *bounds)["raw"] for group in (source, valid)]
        cells, cycles = cell_rows(source)
        valid_ids, _ = cell_rows(valid)
        mask = np.isin(ids, valid_ids)
        np.testing.assert_array_equal(ids[mask], valid_ids)
        labels = targets(source, 2.)
        indices, _ = training_context(author, labels, SEED, expected)
        for key, predictions, count in candidates(x, cells, cycles, labels, indices, query, valid_ids, args.device, kan, SEED):
            parameters[key] = count
            pred.loc[mask, key] = predictions
            print(f"Fold {fold+1}: {key}", flush=True)
    result = []
    by_cell = []
    for name, count in parameters.items():
        metrics, detail = summarize(ids, y, pred[name].to_numpy())
        result.append(dict(model=name, parameters=count, **metrics))
        by_cell.append(detail.assign(model=name))
    args.output.mkdir(exist_ok=True, parents=True)
    summary = pd.DataFrame(result).sort_values("macro_rmse_pp")
    summary.to_csv(args.output / "validation.csv", index=False)
    pd.concat(by_cell).to_csv(args.output / "per_battery.csv", index=False)
    pred.to_csv(args.output / "oof.csv.gz", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
