"""Paired author and ReCharge metrics for the published README and Word report."""

import json

import numpy as np
import pandas as pd

from soh.release.summary import read_best_observed


def display_weights(plan):
    """Attach the fitted width to a neural component's name in a release table."""
    names = {"lstm": "LSTM", "gru": "GRU", "transformer": "Transformer", "kan": "KAN", "kan_pi": "PI-KAN"}
    return {f"{names[k]} (ширина {plan['widths'][k]})" if k in names else k: w
            for k, w in plan["weights"].items()}


def refined_peng(root, current):
    """Use the jointly selected Peng result when the optional refinement was run."""
    folder = root / "peng_physics_final"
    if not folder.is_dir():
        folder = root / "peng_online_refinement"
    comparison, choices = folder / "comparison.csv", folder / "plans.json"
    if not comparison.exists() and not choices.exists():
        return current

    measured = pd.read_csv(comparison).set_index("group", verify_integrity=True)
    plans = json.loads(choices.read_bytes())
    if set(current.group) != set(measured.index) or set(plans) != set(measured.index):
        raise ValueError("Incomplete Peng refinement")
    result = current.set_index("group", verify_integrity=True).copy()
    measured = measured.loc[result.index]
    columns = ["author_rmse", "author_mape"]
    np.testing.assert_allclose(measured[columns], result[columns], rtol=0, atol=1e-8)
    for group, row in measured.iterrows():
        plan = plans[group]
        selected = plan["selected"]
        if selected != row.choice:
            raise ValueError(f"Different Peng selection for {group}")
        base = plan["base"]
        recipe = base if selected in ("holt", "bias", "temporal") else plan[selected]
        weights = recipe["anchor_weights"] if selected == "observer" else recipe["weights"]
        notes = []
        if recipe["span"] > 1:
            notes.append(f"Холт, span {recipe['span']}")
        if selected == "bias":
            correction = plan["bias"]
            notes.append(f"поправка `{correction['method']}`, вес {correction['weight']:g}")
        elif selected == "temporal":
            correction = plan["temporal"]
            direction = ", только нисходящий дрейф" if correction["downward_only"] else ""
            notes.append(f"EMA с поправкой на запаздывание, span {correction['span']}{direction}")
        elif selected == "observer":
            notes.append(f"наблюдатель с моделью `{recipe['model']}`, span {recipe['correction_span']}")
        result.loc[group, ["our_rmse", "our_mape"]] = row[["selected_rmse", "selected_mape"]].to_numpy(dtype=float)
        result.at[group, "weights"] = json.dumps(weights, sort_keys=True)
        result.at[group, "postprocessing"] = "; ".join(notes)
    if not np.isfinite(result[["our_rmse", "our_mape"]]).all().all():
        raise ValueError("Missing selected Peng predictions")
    filter_dir = root / "peng_damage_filter"
    if filter_dir.is_dir():
        filtered = pd.read_csv(filter_dir / "by_group.csv").set_index(["group", "method"], verify_integrity=True)
        choices = json.loads((filter_dir / "plans.json").read_bytes())
        if set(choices) != set(result.index) or len(filtered) != 2 * len(result):
            raise ValueError("Incomplete two-state filter benchmark")
        for group, plan in choices.items():
            columns = ["our_rmse", "our_mape"]
            baseline = filtered.loc[(group, "base")].to_numpy(dtype=float)
            final = filtered.loc[(group, "selected")].to_numpy(dtype=float)
            np.testing.assert_allclose(result.loc[group, columns].to_numpy(dtype=float), baseline, rtol=0, atol=2e-6)
            if plan["params"] is None:
                np.testing.assert_array_equal(final, baseline)
                continue
            result.loc[group, columns] = final
            coefficients = " / ".join(f"{plan['params'][k]:g}" for k in ("damage", "gain", "retention"))
            details = [result.at[group, "postprocessing"], f"фильтр износа и восстановления (kD / kR / ρ = {coefficients})"]
            result.at[group, "postprocessing"] = "; ".join(filter(None, details))
    return result.reset_index()


def article_tables(root):
    def read(path):
        return pd.read_csv(root / path)

    def paired(data, group, author, recharge):
        cols = [group, *author, *recharge]
        values = data[cols].copy()
        values.columns = ["group", "author_rmse", "author_mape", "our_rmse", "our_mape"]
        if values.group.duplicated().any() or values.iloc[:, 1:].isna().any().any():
            raise ValueError("Missing or duplicate article comparison")
        return values

    p = read("full_suite/peng_article_refit.csv")
    results = {}
    # The publication provides RMSE. The paired MAPE comparison uses our author-code refit.
    data = paired(p, "unit", ["refit_rmse_pp", "refit_mape_pct"], ["tabm_stack_rmse_pp", "tabm_stack_mape_pct"])
    results["Peng · online"] = data.assign(paper_rmse=p.paper_rmse_pp, author_model=p.paper_model)
    authors = read("full_suite/online_authors.csv")
    for key, title in [("liu", "Liu PIKAN · online"), ("wang", "Wang PINN · online")]:
        rows = authors.loc[(authors.author == key) & authors.scored]
        model = "PIKAN (opt)" if key == "liu" else "PINN4SOH"
        results[title] = paired(rows, "group", ["author_rmse_pp", "author_mape_pct"], ["online_rmse_pp", "online_mape_pct"]).assign(author_model=model)
    results["Zhao PGKAN · online"] = paired(read("author_refit/pgkan_online.csv"), "group",
        ["author_rmse_pp", "author_mape_pct"], ["online_rmse_pp", "online_mape_pct"]).assign(author_model="PGKAN")
    liu = paired(read("full_refit/liu.csv"), "label",
        ["paper_rmse", "paper_mape"], ["recharge_rmse", "recharge_mape"])
    table71 = root / "published_table71.csv"
    if not table71.is_file():
        # A fresh refit directory can contain only generated metrics; the article table is fixed.
        from soh.constants import PROCESSED_RESULTS
        table71 = PROCESSED_RESULTS / "published_table71.csv"
    paper = pd.read_csv(table71)
    paper["label"] = [dataset if pd.isna(batch) else f"{dataset}_B{int(batch)}"
                      for dataset, batch in zip(paper.dataset, paper.batch, strict=True)]
    models = []
    for row in liu.itertuples():
        winners = []
        for metric in ("RMSE", "MAPE"):
            group = paper[(paper.label == row.group) & (paper.metric == metric)]
            # table_value is the precision printed by Liu. Keep all ties at that precision.
            best = group.loc[group.table_value == group.table_value.min()]
            if best.empty or not best.converted_value.sub(getattr(row, "author_" + metric.lower())).abs().lt(1e-10).all():
                raise ValueError(f"Liu table 7.1 disagrees with {row.group} {metric}")
            winners.append(", ".join(best.model))
        models.append(winners[0] if winners[0] == winners[1] else f"RMSE — {winners[0]}<br>MAPE — {winners[1]}")
    results["Liu PIKAN · offline"] = liu.assign(author_model=models)
    results["Wang PINN · offline"] = paired(read("author_refit/wang_archive.csv"), "group",
        ["wang_rmse_pp", "wang_mape_pct"], ["recharge_rmse_pp", "recharge_mape_pct"]).assign(author_model="PINN4SOH")
    y = read("yohannes_chemistries/matched_offline.csv")
    for title, base in [("среднее ошибок", "mean10_metrics"), ("ансамбль", "mean10_forecasts")]:
        results[f"Yohannes · offline · {title}"] = paired(y, "dataset",
            [base + "_rmse_pp", base + "_mape_pct"], ["rmse_pp", "mape_pct"]).assign(author_model="IAW-PI-EKAN × 10")
    if not (root / "online_neural_blends/comparisons.csv").exists():
        results["Peng · online"] = refined_peng(root, results["Peng · online"])
        return results
    extension = read("online_neural_blends/comparisons.csv")
    for name, rows in extension.groupby("protocol", sort=False):
        if " · online" not in name:
            continue
        if name in results and set(results[name].group) != set(rows.group):
            raise ValueError(f"Online neural comparison lost groups in {name}")
        data = paired(rows, "group", ["author_rmse", "author_mape"], ["our_rmse", "our_mape"])
        data = data.assign(author_model=rows.author_model, weights=rows.weights)
        if name == "Peng · online":
            data["paper_rmse"] = rows.author_paper_rmse
        results[name] = data
    results["Peng · online"] = refined_peng(root, results["Peng · online"])
    return results


def summary_rows(tables):
    for name, data in tables.items():
        means = data.mean(numeric_only=True)
        wins = ((data.our_rmse < data.author_rmse) & (data.our_mape < data.author_mape)).sum()
        yield name, means, f"{wins}/{len(data)}"


def blend_text(weights):
    if not weights or any(v <= 0 for v in weights.values()) or not np.isclose(sum(weights.values()), 1, rtol=0, atol=1e-5):
        raise ValueError("Expected positive model weights summing to one")
    parts = []
    for name, weight in sorted(weights.items(), key=lambda item: -item[1]):
        percent = f"{100 * weight:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        parts.append(f"`{name}` {percent}%")
    return " + ".join(parts)


def article_blends(tables, root):
    peng = json.loads((root / "peng_tabm/weights.json").read_bytes())
    recipes = {row["label"]: row["components"] + (" 100%" if row["model_count"] == 1 else "")
               for row in read_best_observed(root)}
    # Wang's archive comparison scores the same liu_test_predictions on Wang's matched rows.
    blends = {"Liu PIKAN · offline": recipes, "Wang PINN · offline": recipes,
              "Peng · online": {row["unit"]: blend_text(row["cell_bagged"]) for row in peng}}
    author_rows = pd.read_csv(root / "full_suite/online_authors.csv").query("scored")
    for author, title in [("liu", "Liu PIKAN · online"), ("wang", "Wang PINN · online")]:
        blends[title] = {r.group: blend_text(json.loads(r.online_weights))
                         for r in author_rows[author_rows.author == author].itertuples()}
    pgkan = pd.read_csv(root / "author_refit/pgkan_online.csv")
    blends["Zhao PGKAN · online"] = {r.group: blend_text(json.loads(r.weights)) for r in pgkan.itertuples()}
    yohannes = pd.read_csv(root / "yohannes_chemistries/matched_offline.csv")
    labels = {"spline": "PLS + сплайны", "ridge": "квадратичный Ridge", "rbf": "PLS + RBF"}
    chemistries = {r.dataset: blend_text({labels.get(k, k): v["weight"] for k, v in json.loads(r.composition).items()})
                   for r in yohannes.itertuples()}
    for ref in ("среднее ошибок", "ансамбль"):
        blends[f"Yohannes · offline · {ref}"] = chemistries
    for title, frame in tables.items():
        if "weights" in frame:
            blends[title] = {r.group: blend_text(json.loads(r.weights)) for r in frame.itertuples()}
        if "postprocessing" in frame:
            for row in frame.itertuples():
                if row.postprocessing:
                    blends[title][row.group] += "<br>" + row.postprocessing
        if set(frame.group) != set(blends[title]):
            raise ValueError(f"Model composition does not match the evaluated groups for {title}")
    return blends


def number(x):
    return f"{x:.3f}".replace(".", ",")


def peng_cohort():
    from soh.constants import PROCESSED_RESULTS

    src = pd.read_csv(PROCESSED_RESULTS / "architecture_search/peng_tuned_comparison.csv").set_index("unit", verify_integrity=True)
    if len(src) != 11 or src.cycles.sum() != 68119 or src.test_cells.sum() != 82:
        raise ValueError("Unexpected strict-online cohort")
    return src
