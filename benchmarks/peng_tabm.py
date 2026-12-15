"""Evaluate the official TabM on Peng's fixed battery splits with source-only selection."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from soh.metrics import summarize
from soh.blend_selection import cell_bagged_weights
from soh.causal_capacity import charge_views
from soh.constants import XJTU_PENG2026_COMMIT
from soh.cycle_data import verify_commit
from soh.peng.data import (
    WANG_DATA_COMMIT,
    article_archive,
    author_api,
    build_features,
    cell_rows,
    nominal_capacity,
    read_cells,
    source_bounds,
    source_folds,
    split_paths,
    targets,
    training_context,
)
from soh.peng.evaluation import rank_source_predictions


CONFIGS = {"tabm_raw": ("raw", 48), "tabm_history": ("history", 64)}
KEY = ["cell", "original_row"]
TEST_KEY = ["seed", *KEY]
SEEDS = range(5)
METRICS = ("macro_rmse_pp", "macro_mape_pct")


def make_network(n_features, width):
    from tabm import TabM

    return TabM.make(n_num_features=n_features, d_out=1, arch_type="tabm",
                     n_blocks=2, d_block=width, dropout=.1, k=2)


def fit_network(train, y, seed, width):
    torch.manual_seed(seed)
    model = make_network(train.shape[1], width)
    centre, scale = train.mean(0), train.std(0)
    scale[scale < 1e-8] = 1.
    xt = torch.tensor(np.clip((train - centre) / scale, -6, 6), dtype=torch.float32)
    mean, std = y.mean(), max(y.std(), 1e-6)
    yt = torch.tensor((y - mean) / std, dtype=torch.float32)[:, None]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    model.train()
    for _ in range(40):
        for batch in torch.randperm(len(y)).split(256):
            yp = model(xt[batch]).squeeze(-1)
            # Following TabM, score each head separately before averaging its loss.
            loss = (yp - yt[batch]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return {"width": width, "weights": model.state_dict(), "centre": torch.tensor(centre),
            "scale": torch.tensor(scale), "mean": float(mean), "std": float(std)}


def inference(state, query):
    model = make_network(query.shape[1], state["width"])
    model.load_state_dict(state["weights"])
    model.eval()
    normalized = (query - state["centre"].numpy()) / state["scale"].numpy()
    values = torch.tensor(np.clip(normalized, -6, 6), dtype=torch.float32)
    with torch.inference_mode():
        pred = torch.cat([model(chunk).squeeze(-1).mean(dim=1) for chunk in values.split(512)])
    return pred.numpy().astype(float) * state["std"] + state["mean"]


def forecast(source, query, nominal, author, names, seed):
    bounds = source_bounds(source)
    required = [CONFIGS[n][0] for n in names]
    x = build_features(source, *bounds, required, author, age_last=False)
    query_x = build_features(query, *bounds, required, author, age_last=False)
    y, ids, context = sampled(source, nominal, author, seed)
    pred = {}
    for name in names:
        view, width = CONFIGS[name]
        pred[name] = inference(fit_network(x[view][ids], y[ids], seed, width), query_x[view])
    return pred, context


def oof_unit(folder, train, q, author):
    cells, rows = cell_rows(train)
    table = pd.DataFrame(dict(cell=cells, original_row=rows, target=targets(train, q))).set_index(KEY)
    folds = []
    for source, valid in source_folds(train):
        cv_cells, cv_rows = cell_rows(valid)
        keys = pd.MultiIndex.from_arrays((cv_cells, cv_rows), names=KEY)
        forecasts, context = forecast(source, valid, q, author, list(CONFIGS), 0)
        for name, pred in forecasts.items():
            table.loc[keys, name] = pred
        folds.append(dict(source=[c.cell_id for c in source], valid=[c.cell_id for c in valid], **context))
    if table.index.has_duplicates or table.isna().any().any():
        raise ValueError(f"{folder.name}: incomplete OOF")
    table.to_csv(folder / "oof.csv.gz", float_format="%.12g")
    (folder / "folds.json").write_text(json.dumps(folds, indent=2), encoding="utf8")


def sampled(source, q, author, seed):
    y = targets(source, q)
    ids, manifest = training_context(author, y, seed)
    return y, ids, manifest


def select_tabm(frame):
    cells = frame.cell.to_numpy()

    def errors(p):
        value, _ = summarize(cells, frame.target.to_numpy(), p)
        return np.array([value[k] for k in METRICS])

    denominator = errors(frame.ridge.to_numpy()).clip(min=1e-10)
    costs = {k: float((errors(frame[k].to_numpy()) / denominator).mean()) for k in CONFIGS}
    return min(costs, key=costs.get), costs


def refit_source(folder, train, q, author):
    oof = pd.read_csv(folder / "oof.csv.gz")
    lookup = []
    for fitting, valid in source_folds(train):
        y, ids, _ = sampled(fitting, q, author, 0)
        bounds = source_bounds(fitting)
        xt = charge_views(fitting, *bounds)["raw"]
        xv = charge_views(valid, *bounds)["raw"]
        ridge = Ridge(alpha=1.).fit(xt[ids], y[ids]).predict(xv)
        cells, rows = cell_rows(valid)
        lookup.append(pd.DataFrame(dict(cell=cells, original_row=rows, ridge=ridge)))
    oof = oof.merge(pd.concat(lookup), on=KEY, validate="one_to_one")
    chosen, costs = select_tabm(oof)
    view, width = CONFIGS[chosen]
    x = build_features(train, *source_bounds(train), [view], author, age_last=False)[view]
    contexts = {}
    for seed in SEEDS:
        y, ids, context = sampled(train, q, author, seed)
        state = fit_network(x[ids], y[ids], seed, width)
        torch.save(state, folder / f"fit_{seed}.pt")
        contexts[str(seed)] = context
    manifest = dict(tabm=chosen, oof=costs, contexts=contexts)
    (folder / "source_refit.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


def matched(old, new, keys):
    a, b = old.set_index(keys), new.set_index(keys)
    if a.index.has_duplicates or b.index.has_duplicates or not a.index.equals(b.index):
        raise ValueError("Prediction keys, order, or multiplicity differ")
    np.testing.assert_allclose(a.target, b.target, rtol=0, atol=1e-8)
    return a.join(b.drop(columns="target"))


def freeze(folder, run):
    selection = json.loads((run / "selection.json").read_bytes())
    folds = json.loads((folder / "folds.json").read_bytes())
    if selection["folds"] != folds:
        raise ValueError(f"{folder.name}: OOF battery identities or sampled training contexts differ")
    frame = matched(pd.read_csv(run / "oof_predictions.csv.gz"), pd.read_csv(folder / "oof.csv.gz"), KEY)
    ids = frame.index.get_level_values("cell").to_numpy()
    y = frame.target.to_numpy()
    reference, _ = summarize(ids, y, frame.ridge.to_numpy())

    def cost(p):
        summary, _ = summarize(ids, y, p)
        return float(np.mean([summary[k] / max(reference[k], 1e-10) for k in METRICS]))

    costs = {k: cost(frame[k].to_numpy()) for k in CONFIGS}
    name = min(costs, key=costs.get)
    refit = json.loads((folder / "source_refit.json").read_bytes())
    if name != refit["tabm"]:
        raise ValueError("TabM configuration differs between independent and joint OOF")
    np.testing.assert_allclose([costs[k] for k in CONFIGS],
                               [refit["oof"][k] for k in CONFIGS], atol=1e-6, rtol=0)
    original_names = sorted(selection["refit"])
    original_bag = cell_bagged_weights(frame[original_names], y, ids)
    original_bag = {k: float(w) for k, w in zip(original_names, original_bag) if w > 0}
    retained = sorted(set(original_names) | {name, "ridge"})
    pool = {k: frame[k].to_numpy() for k in retained}
    single, greedy, _, _ = rank_source_predictions(ids, y, pool)
    bag_members = sorted([*original_names, name])
    bag = cell_bagged_weights(frame[bag_members], y, ids)
    bagged = {k: float(w) for k, w in zip(bag_members, bag) if w > 0}
    # TabM's two jointly trained heads each count toward the five-model limit.
    def respect_head_limit(weights, original):
        if name not in weights:
            return original
        if len(weights) <= 4:
            return weights
        alternatives = []
        for remove in weights:
            if remove == name:
                continue
            keep = {k: w / (1 - weights[remove]) for k, w in weights.items() if k != remove}
            alternatives.append((cost(sum(pool[k] * v for k, v in keep.items())), keep))
        return min(alternatives, key=lambda item: item[0])[1]

    greedy = respect_head_limit(greedy, selection["weights"])
    bagged = respect_head_limit(bagged, original_bag)
    for weights in (greedy, bagged):
        if len(weights) + int(name in weights) > 5 or not set(weights) <= set(retained) or not np.isclose(sum(weights.values()), 1):
            raise ValueError("Ensemble exceeds its deployable shortlist")
    old_forecast = sum(frame[k].to_numpy() * w for k, w in selection["weights"].items())
    residual_correlation = float(np.corrcoef(frame[name].to_numpy() - y, old_forecast - y)[0, 1])
    return dict(unit=folder.name, tabm=name, best_single=single, candidate_oof=costs,
                tabm_vs_old_greedy_oof_residual_correlation=residual_correlation,
                greedy=greedy, cell_bagged=bagged, original_greedy=selection["weights"],
                original_single=selection["single"], original_cell_bagged=original_bag, configs=CONFIGS)


def evaluate(folder, base, source, query, q, author, plan):
    recorded = json.loads((base / "contexts.json").read_bytes())
    view = CONFIGS[plan["tabm"]][0]
    bounds = source_bounds(source)
    incoming = build_features(query, *bounds, [view], author, age_last=False)[view]
    stored = json.loads((folder / "source_refit.json").read_bytes())
    cell, row = cell_rows(query)
    train_y = targets(source, q)
    xu = charge_views(source, *bounds)["raw"]
    xq = charge_views(query, *bounds)["raw"]
    estimated = []
    for seed in SEEDS:
        if stored["contexts"][str(seed)] != recorded[str(seed)] or stored["tabm"] != plan["tabm"]:
            raise ValueError(f"{folder.name}/{seed}: context hash mismatch")
        state = torch.load(folder / f"fit_{seed}.pt", weights_only=True, map_location="cpu")
        frame = pd.DataFrame(dict(seed=seed, cell=cell, original_row=row))
        frame[plan["tabm"]] = inference(state, incoming)
        if seed == 0:
            # A prediction should be independent of batch size and row order.
            probe = np.unique([0, len(row) // 2, len(row) - 1])[::-1]
            expected = frame[plan["tabm"]].to_numpy()[probe]
            np.testing.assert_allclose(inference(state, incoming[probe]), expected, atol=2e-6, rtol=0)
            np.testing.assert_allclose(inference(state, incoming[[probe[0]]]), expected[:1], atol=2e-6, rtol=0)
        # The shortlist can omit Ridge. Refit on the same rows to recover the reference scores.
        ids, _ = author.subsample(np.arange(len(train_y)), train_y, author.context_cap, seed)
        frame["ridge_replay"] = Ridge(alpha=1.).fit(xu[ids], train_y[ids]).predict(xq)
        estimated.append(frame)
    truth = targets(query, q)
    local = pd.concat(estimated, ignore_index=True)
    local["target"] = np.tile(truth, len(SEEDS))
    old = pd.read_csv(base / "test_predictions.csv.gz")
    merged = matched(old, local, TEST_KEY).reset_index()
    if "ridge" in merged:
        np.testing.assert_allclose(merged["ridge_replay"], merged.ridge, rtol=1e-7, atol=1e-7)
    else:
        merged["ridge"] = merged["ridge_replay"]
    rules = {"old_single": {plan["original_single"]: 1.}, "old_greedy": plan["original_greedy"],
             "old_cell_bagged": plan["original_cell_bagged"], "tabm": {plan["tabm"]: 1.},
             "new_single": {plan["best_single"]: 1.}, "new_greedy": plan["greedy"],
             "new_cell_bagged": plan["cell_bagged"]}
    metrics = []
    for name, weights in rules.items():
        merged[name] = sum(merged[k] * v for k, v in weights.items())
        for seed, subset in merged.groupby("seed", sort=True):
            result, _ = summarize(subset.cell.to_numpy(), subset.target.to_numpy(), subset[name].to_numpy())
            metrics.append(dict(unit=folder.name, model=name, seed=seed, **result))
    for a, b in (("heldout_single", "old_single"), ("heldout_blend", "old_greedy")):
        np.testing.assert_allclose(merged[a], merged[b], rtol=2e-8, atol=2e-8)
    merged[[*TEST_KEY, "target", *rules]].to_csv(folder / "test_predictions.csv.gz", index=False)
    pd.DataFrame(metrics).to_csv(folder / "by_seed.csv", index=False)


def publish(output, destination, groups, paper):
    plans = json.loads((output / "selection.json").read_bytes())
    if {p["unit"] for p in plans} != set(groups):
        raise ValueError("Selection does not cover the requested units")
    rows = []
    for group in groups:
        table = pd.read_csv(output / group / "by_seed.csv")
        if table.duplicated(["model", "seed"]).any() or not (table.groupby("model").seed.nunique() == len(SEEDS)).all():
            raise ValueError(f"{group}: incomplete five-context result")
        medians = table.groupby("model")[list(METRICS)].median()
        for model, data in medians.iterrows():
            reference = ("old_cell_bagged" if "cell_bagged" in model else
                         "old_greedy" if "greedy" in model else "old_single")
            row = dict(unit=group, model=model, comparison=reference, **data.to_dict(),
                       peng_best_rmse_pp=paper[group]["peng_best_rmse_pp"])
            for metric in METRICS:
                row[metric + "_gain_pct"] = 100 * (1 - data[metric] / medians.loc[reference, metric])
            rows.append(row)
    destination.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(destination / "summary.csv", index=False)
    (destination / "weights.json").write_text(json.dumps(plans, indent=2) + "\n", encoding="utf8")
    report = destination / "README.md"
    if report.is_file():
        begin, end = "<!-- tabm-results -->", "<!-- /tabm-results -->"
        prefix, block = report.read_text(encoding="utf8").split(begin)
        _, suffix = block.split(end)
        values = results.set_index(["unit", "model"])
        lines = ["В каждой паре первое число — RMSE в п.п. SoH, второе — MAPE в процентах.", "",
                 "| Группа | Одиночная по OOF до TabM | TabM отдельно | Greedy до | Greedy с TabM в пуле | По батареям до | По батареям с TabM в пуле |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        methods = ("old_single", "tabm", "old_greedy", "new_greedy", "old_cell_bagged", "new_cell_bagged")
        for group in groups:
            formatted = []
            for model in methods:
                pair = values.loc[(group, model), list(METRICS)].to_numpy(float)
                formatted.append(" / ".join(f"{v:.3f}".replace(".", ",") for v in pair))
            lines.append("| " + " | ".join([group, *formatted]) + " |")
        for name, title in (("greedy", "При последовательном добавлении моделей"),
                            ("cell_bagged", "При подборе с исключением батарей")):
            current = values.xs("new_" + name, level="model")[list(METRICS)]
            previous = values.xs("old_" + name, level="model")[list(METRICS)]
            delta = current - previous
            better = (delta < -1e-7).all(axis=1).sum()
            worse = (delta > 1e-7).all(axis=1).sum()
            same = (delta.abs() < 1e-7).all(axis=1).sum()
            mixed = len(delta) - better - worse - same
            lines += ["", f"{title} обе ошибки уменьшились в {better} из {len(delta)} групп, "
                      f"выросли в {worse}, остались прежними в {same}. Разнонаправленные изменения — в {mixed}."]
        report.write_text(prefix + begin + "\n\n" + "\n".join(lines) + "\n\n" + end + suffix, encoding="utf8")


def run_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["oof", "fit", "freeze", "test", "report"])
    for name in ["author", "data", "base", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--units", nargs="+")
    parser.add_argument("--report", type=Path, default=Path("processed_results/peng_tabm"))
    args = parser.parse_args()
    if version("tabm") != "0.0.3":
        raise ValueError("Expected official tabm==0.0.3")
    verify_commit(args.author, XJTU_PENG2026_COMMIT)
    verify_commit(args.data.parent, WANG_DATA_COMMIT)
    author = author_api(args.author.resolve())
    archived, paper = article_archive(args.author)
    units = {unit: (dataset, batch) for unit, dataset, batch in author.data.FIT_UNITS}
    groups = args.units or list(units)
    if len(set(groups)) != len(groups) or not set(groups) <= units.keys():
        parser.error("Unknown or duplicate units")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "report":
        publish(args.output, args.report, groups, paper)
        return
    if args.phase == "freeze":
        plans = [freeze(args.output / unit, args.base / unit) for unit in groups]
        path = args.output / "selection.json"
        serialized = json.dumps(plans, indent=2) + "\n"
        if path.exists() and path.read_text(encoding="utf8") != serialized:
            raise ValueError("A different selection has already been locked at this path")
        path.write_text(serialized, encoding="utf8")
        return
    plans = {}
    if args.phase == "test":
        plans = {p["unit"]: p for p in json.loads((args.output / "selection.json").read_bytes())}
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for unit in groups:
            folder = args.output / unit
            folder.mkdir(exist_ok=True)
            train_paths, test_paths = split_paths(args.data, *units[unit], archived[unit], author)
            nominal = nominal_capacity(*units[unit], author)
            train = read_cells(train_paths, archived[unit], author)
            if args.phase == "oof":
                oof_unit(folder, train, nominal, author)
            elif args.phase == "fit":
                refit_source(folder, train, nominal, author)
            else:
                query = read_cells(test_paths, archived[unit], author)
                evaluate(folder, args.base / unit, train, query, nominal, author, plans[unit])
            print(unit, args.phase, "complete", flush=True)


if __name__ == "__main__":
    run_main()
