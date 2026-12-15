"""Compare the fixed ReCharge ensemble with and without a retrained PI-EKAN."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.constants import ARTIFACTS, MAX_ENSEMBLE_MODELS, PROCESSED_RESULTS, REPLAY_YOHANNES_COMMIT, YOHANNES_CHECKOUT
from soh.cycle_data import verify_commit
from soh.yohannes.chemistry_data import FOLDERS, PUBLISHED_WINDOW, SIGNALS, build_split
from soh.yohannes.chemistry_models import candidates, scores


def original_inputs(author, group, mode, loader, meta, window=PUBLISHED_WINDOW):
    folder = author / "DataSet" / FOLDERS[group] / window
    cfg = loader.get_dataset_config(group, dataset_dir=folder)
    with redirect_stdout(StringIO()):
        data = loader.load_dataset(SimpleNamespace(normalization_method="min-max", batch_size=256), cfg)
    if mode == "offline":
        return {p: data[p].dataset.tensors[0] for p in ("valid", "test")}
    cells = {p.stem.lower(): p for p in folder.glob("*.csv")}
    processor = data["processor"]
    result = {}
    for part in ("valid", "test"):
        inputs = []
        for cell, frame in meta[part].groupby("cell", sort=False):
            raw = pd.read_csv(cells[cell.lower()])
            rows = frame.cycle.to_numpy(dtype=int)
            previous = rows - int(mode == "online")
            signals = raw.iloc[previous][SIGNALS].copy()
            signals["cycle_index"] = previous
            values = processor._apply_normalization(signals).to_numpy(np.float32)
            # The online inputs may lie outside the range used to train PI-EKAN.
            inputs.append(np.clip(values, -1, 1))
        result[part] = torch.from_numpy(np.concatenate(inputs))
    return result


def prepare(group, author, source, mode, loader, window=PUBLISHED_WINDOW):
    base = source / "tables"
    suffix = "_after_charge" if mode == "after_charge" else ""
    records = pd.read_csv(base / f"{group}{suffix}_models.csv")
    row = records[(records["mode"] == mode) & (records.family == "blend")].iloc[0]
    composition = json.loads(row.config)
    x, meta, _ = build_split(author, group, mode, loader, window)
    selected = {k: v["config"] for k, v in composition.items()}
    by_part = {p: meta[p].copy() for p in ("valid", "test")}
    for family, config, predict in candidates(x, meta, selected):
        if config != selected[family]:
            raise ValueError(f"{group}/{mode}/{family}: refit changed its selected configuration")
        for part in by_part:
            by_part[part][family] = predict(x[part])
    reb = sum(by_part["test"][k] * v["weight"] for k, v in composition.items())
    expected = pd.read_csv(source / "predictions" / f"{group}_{mode}_predictions.csv.gz")
    np.testing.assert_allclose(reb, expected.prediction, atol=3e-6, rtol=0)
    original = original_inputs(author, group, mode, loader, meta, window)
    cache = source / "blend_inputs"
    cache.mkdir(exist_ok=True)
    for part, table in by_part.items():
        table.to_csv(cache / f"{group}_{mode}_{part}.csv.gz", index=False)
        np.save(cache / f"{group}_{mode}_{part}.npy", original[part].numpy(), allow_pickle=False)
    (cache / f"{group}_{mode}.json").write_text(json.dumps(composition), encoding="utf8")


def mix(group, mode, source, network):
    folder = source / "blend_inputs"
    prefix = f"{group}_{mode}"
    composition = json.loads((folder / f"{prefix}.json").read_text(encoding="utf8"))
    def load(part):
        data = pd.read_csv(folder / f"{prefix}_{part}.csv.gz")
        x = torch.from_numpy(np.load(folder / f"{prefix}_{part}.npy", allow_pickle=False))
        with torch.inference_mode():
            data["IAW-PI-EKAN"] = torch.cat([network(c) for c in x.split(512)]).numpy().ravel()
        return data
    val = load("valid")
    y = val.target.to_numpy()
    idx = list(val.groupby("cell", sort=False).indices.values())
    def metric(pred):
        result = [scores(y[i], pred[i]) for i in idx]
        return np.mean([[r["rmse_pp"], r["mape_pct"]] for r in result], axis=0)
    def forecast(frame, weights):
        return sum(frame[k].to_numpy() * w for k, w in weights.items())
    base = {k: v["weight"] for k, v in composition.items()}
    reference = metric(forecast(val, base)).clip(min=1e-12)
    best, cost = base, 1.
    retained = sorted(base, key=base.get, reverse=True)[:MAX_ENSEMBLE_MODELS - 1]
    total = sum(base[k] for k in retained)
    for i in range(1, 101):
        w = i / 100.
        proposed = {k: (1-w) * base[k] / total for k in retained if w < 1}
        proposed["IAW-PI-EKAN"] = w
        loss = (metric(forecast(val, proposed)) / reference).mean()
        if loss < cost - 1e-10:
            best, cost = proposed, loss
    test = load("test")
    p = forecast(test, best)
    test.assign(hybrid=p)[["cell","cycle","target","hybrid"]].to_csv(
        source / "predictions" / f"{prefix}_hybrid.csv.gz", index=False)
    base_test = scores(test.target, forecast(test, base))
    pi_test = scores(test.target, test["IAW-PI-EKAN"])
    return dict(dataset=group, mode=mode, rows=len(test), weights=json.dumps(best, sort_keys=True),
                base_rmse_pp=base_test["rmse_pp"], base_mape_pct=base_test["mape_pct"],
                pi_rmse_pp=pi_test["rmse_pp"], pi_mape_pct=pi_test["mape_pct"],
                validation_cost=cost, **scores(test.target, p))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, default=YOHANNES_CHECKOUT)
    parser.add_argument("--source", type=Path, default=ARTIFACTS / "yohannes_chemistry_refit")
    parser.add_argument("--refit", type=Path, default=ARTIFACTS / "yohannes_author_refit")
    parser.add_argument("--out", type=Path, default=PROCESSED_RESULTS / "yohannes_chemistries/refit_blend.csv")
    parser.add_argument("--datasets", nargs="+", choices=FOLDERS, default=list(FOLDERS))
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    verify_commit(args.author, REPLAY_YOHANNES_COMMIT)
    sys.path.insert(0, str(args.author.resolve()))
    from dataloader import dataloader as loader
    from model.pi_ekan import PIEfficientKAN

    rows = []
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for group in args.datasets:
            if not args.prepare:
                network = PIEfficientKAN([8, 20, 1]).eval()
                state = torch.load(args.refit / group / "solution_u.pth", map_location="cpu", weights_only=True)
                network.load_state_dict(state)
            for mode in ("online", "after_charge", "offline"):
                if args.prepare:
                    prepare(group, args.author, args.source, mode, loader)
                else:
                    rows.append(mix(group, mode, args.source, network))
    if rows:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
