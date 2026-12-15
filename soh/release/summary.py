import argparse
import csv
import gzip
import json
from statistics import mean
from soh.constants import (
    MAX_ENSEMBLE_MODELS as MODEL_LIMIT,
    PROCESSED_RESULTS as ROOT,
    SUMMARY_DISPLAY_COMPONENTS as DISPLAY_COMPONENTS,
    SUMMARY_METRICS as METRICS,
)


def read_csv(relative_path, root=ROOT):
    path = root / relative_path
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def read_final(root=ROOT):
    return read_csv("history_guard/comparison.csv", root)


def read_wide_observed(root=ROOT):
    """Compare saved full-history runs on the matched test of Table 7.1."""
    configurations = {
        "XJTU_B1": "PIKAN · SmoothedMAPE",
        "XJTU_B2": "Ансамбль со сглаживанием",
        "XJTU_B3": "Ансамбль с поправкой смещения",
        "XJTU_B4": "Ансамбль с Ridge-калибровкой",
        "XJTU_B5": "Ансамбль с профильной калибровкой",
        "XJTU_B6": "Переносимый ансамбль",
        "TJU_B1": "Ансамбль со сглаживанием",
        "TJU_B2": "Гибрид профильного ансамбля и компактных моделей",
        "TJU_B3": "Профильный ансамбль",
        "MIT": "HistGB + ExtraTrees",
        "HUST": "Профильный ансамбль",
    }
    sources = {
        "full_history/all_model_metrics.csv.gz": read_csv("full_history/all_model_metrics.csv.gz", root),
        "history_guard/smoothing_candidates.csv": read_csv("history_guard/smoothing_candidates.csv", root),
    }
    nested = json.loads((root / "full_history/displayed_recipe_components.json").read_text(encoding="utf-8"))
    results = []
    for row in read_final(root):
        label = row["label"]
        limits = [min(float(row[f"paper_{m}"]), float(row[f"exact_paper_{m}"])) for m in METRICS]
        reference = [float(row[f"new_{m}"]) for m in METRICS]
        candidates = [(reference, configurations[label], "history_guard/comparison.csv", row["source"],
                       row["reference_recipe"])]
        for source, records in sources.items():
            for record in records:
                if record["label"] != label:
                    continue
                for key in ("test_cells", "matched_rows"):
                    if record[key] != row[key]:
                        raise ValueError(f"{source}: {label} has different {key}")
                scores = [float(record[f"author_{m}"]) for m in METRICS]
                if not all(0 < score <= prev + 1e-12 for score, prev in zip(scores, reference)):
                    continue
                recipe = record["recipe"]
                run = record.get("run", "history_guard")
                model = recipe
                if recipe.startswith("profile_"):
                    share = 100 * float(recipe.removeprefix("profile_"))
                    model = f"Ансамбль с профильной поправкой {share:g}%"
                elif run == "full_history_profiles" and recipe.startswith("blend_top_"):
                    model = "Профильный ансамбль"
                candidates.append((scores, model, source, run, recipe))
        scores, model, source, run, recipe = min(
            candidates, key=lambda item: round(max(score / limit for score, limit in zip(item[0], limits)), 12)
        )
        adjustment = None
        if run.startswith("full_history_"):
            record = next(r for r in sources["full_history/all_model_metrics.csv.gz"]
                          if (r["label"], r["run"], r["recipe"]) == (label, run, recipe)
                          and [float(r[f"author_{m}"]) for m in METRICS] == scores)
            weights = json.loads(record["weights_pct"])
        else:
            detail = nested[label]
            if (detail["run"], detail["recipe"]) != (run, recipe):
                raise ValueError(f"Component provenance differs from the selected recipe for {label}")
            weights = detail["weights_pct"]
            adjustment = detail["adjustment"]
        components = weights_text(weights)
        if adjustment:
            components += f". {adjustment}"
        paper = [float(row[f"paper_{m}"]) for m in METRICS]
        results.append(dict(
            label=label, model=model, components=components, model_count=len(weights),
            source=source, run=run, recipe=recipe,
            paper_rmse=paper[0], paper_mape=paper[1], rmse=scores[0], mape=scores[1],
            gain_rmse=100 * (1 - scores[0] / paper[0]), gain_mape=100 * (1 - scores[1] / paper[1]),
            test_cells=int(row["test_cells"]), matched_rows=int(row["matched_rows"]),
        ))
    return results


def read_replay_recipes(root=ROOT):
    rows = read_wide_observed(root)
    source = "full_history/compact_five/comparison.csv"
    compact = {row["label"]: row for row in read_csv(source, root)}
    for row in rows:
        label = row["label"]
        if label not in compact:
            if row["model_count"] > MODEL_LIMIT:
                raise ValueError(f"Missing compact recipe for {label}")
            continue
        saved = compact[label]
        if any(int(saved[key]) != row[key] for key in ("matched_rows", "test_cells")):
            raise ValueError(f"Compact recipe has a different test for {label}")
        model_count = int(saved["model_count"])
        weights = json.loads(saved["weights_pct"])
        if not len(weights) <= model_count <= MODEL_LIMIT:
            raise ValueError(f"Invalid compact recipe size for {label}")
        components = weights_text(weights)
        if model_count > len(weights):
            components += " + профильный корректор"
        recipe = saved["recipe"]
        row.update(model="Компактный ансамбль", components=components, model_count=model_count,
                   source=source, run="compact_five", recipe=recipe)
        for metric in METRICS:
            row[metric] = float(saved[f"author_{metric}"])
            row[f"gain_{metric}"] = 100 * (1 - row[metric] / row[f"paper_{metric}"])
    return rows


def read_best_observed(root=ROOT):
    fresh = {row["label"]: row for row in read_csv("full_refit/liu.csv", root)}
    rows = read_replay_recipes(root)
    if set(fresh) != {row["label"] for row in rows}:
        raise ValueError("Full refit must cover every published Liu group")
    for row in rows:
        result = fresh[row["label"]]
        if (result["recipe"], int(result["test_batteries"]), int(result["matched_cycles"])) != (
            row["recipe"], row["test_cells"], row["matched_rows"],
        ):
            raise ValueError(f"Refit protocol differs for {row['label']}")
        row.update(source="full_refit/liu.csv", run="full_refit")
        for metric in METRICS:
            row[metric] = float(result[f"recharge_{metric}"])
            row[f"gain_{metric}"] = 100 * (1 - row[metric] / row[f"paper_{metric}"])
    return rows


def ru(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def weights_text(weights):
    entries = [(DISPLAY_COMPONENTS.get(name, name), float(weight)) for name, weight in weights.items() if weight]
    if not entries or abs(sum(weight for _, weight in entries) - 100.) > 1e-7:
        raise ValueError("Component weights must sum to 100%")
    if len(entries) == 1:
        return entries[0][0]
    return " + ".join(f"{name} {ru(weight, 2).rstrip('0').rstrip(',')}%" for name, weight in entries)


def table71_lines():
    lines = [
        "| Группа | Состав моделей ReCharge | Моделей | Минимумы статьи | ReCharge | Снижение к статье |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in read_best_observed():
        paper = " / ".join(ru(row[f"paper_{m}"], 2) for m in METRICS)
        ours = " / ".join(ru(row[m], 4) for m in METRICS)
        gains = " / ".join(f"{ru(row[f'gain_{m}'], 1)}%" for m in METRICS)
        label = row["label"].replace("_", " ")
        lines.append(f"| {label} | {row['components']} | {row['model_count']} | {paper} | **{ours}** | {gains} |")
    return lines


def ncm_regime_results():
    rows = read_csv("full_refit/yohannes.csv")
    return {(row["model"], row["regime"]): row for row in rows}


def ncm_regime_lines():
    scores = ncm_regime_results()
    lines = [
        "| Режим | Батарей / циклов | IAW-PI-EKAN | E-KAN | ReCharge, общая модель | ReCharge с 3C-адаптацией | Снижение к PI-EKAN |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    models = ("PI-EKAN", "EKAN", "ReCharge compact", "ReCharge 3C specialist")
    for regime in ("2C", "3C", "R2.5", "NCM"):
        paper, _, _, specialist = [scores[model, regime] for model in models]
        values = [" / ".join(ru(float(scores[model, regime][metric]), 4) for metric in METRICS) for model in models]
        gains = " / ".join(f"{ru(100 * (1 - float(specialist[m]) / float(paper[m])), 1)}%" for m in METRICS)
        scope = "NCM, весь тест" if regime == "NCM" else regime
        lines.append(f"| {scope} | {paper['test_cells']} / {paper['test_rows']} | "
                     + " | ".join(values) + f" | {gains} |")
    return lines


def print_final():
    rows = read_best_observed()
    print("Matched article cycles | RMSE (SoH pp) / MAPE (%)")
    print(f"{'Group':<10} {'Article minima':>17} {'ReCharge':>17}  Source and recipe")
    for row in rows:
        paper = f"{row['paper_rmse']:.4f} / {row['paper_mape']:.4f}"
        ours = f"{row['rmse']:.4f} / {row['mape']:.4f}"
        print(f"{row['label']:<10} {paper:>17} {ours:>17}  {row['run']} / {row['recipe']}")


def print_legacy():
    import pandas as pd

    data = pd.read_csv(ROOT / "comparison.csv")
    metrics = ["full_rmse", "full_mape"]
    print("RMSE (SoH percentage points), MAPE (%)")
    for name in ("incumbent", "best_grouped", "guarded", "previous_opt", "soft_opt"):
        selected = data.loc[data.recipe.eq(name), ["label", *metrics, "both_below_table"]]
        print(f"\n{name}")
        print(selected.round(5).to_string(index=False))


def print_published(scope):
    with (ROOT / "neural_benchmark" / "same_features.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))

    if scope == "article":
        print("Matched article rows · RMSE (SoH pp), MAPE (%)")
        print(f"{'Group':<10} {'RMSE':>9} {'MAPE':>9} {'RMSE limit':>12} {'MAPE limit':>12} {'Both below':>11}  Input history")
        for row in rows:
            passed = row["both_below"].lower() == "true"
            print(f"{row['label']:<10} {float(row['author_rmse']):>9.4f} {float(row['author_mape']):>9.4f} "
                  f"{float(row['rmse_limit']):>12.4f} {float(row['mape_limit']):>12.4f} "
                  f"{'yes' if passed else 'no':>11}  {row['track']}")
        print(f"Both errors below the published limits in {sum(r['both_below'].lower() == 'true' for r in rows)} of {len(rows)} groups.")
    else:
        print("All observable test cycles · RMSE (SoH pp), standard MAPE (%)")
        print(f"{'Group':<10} {'Cycles':>9} {'RMSE':>9} {'MAPE':>9}  Input history")
        for row in rows:
            print(f"{row['label']:<10} {int(row['full_rows']):>9} {float(row['full_rmse']):>9.4f} "
                  f"{float(row['full_mape']):>9.4f}  {row['track']}")


def main():
    parser = argparse.ArgumentParser(description="Read the saved ReCharge benchmark tables.")
    parser.add_argument("--table", choices=("final", "article", "all-cycles", "legacy"), default="final",
                        help="Choose the current comparison, previous article comparison, all-cycle results, or earlier ensembles.")
    args = parser.parse_args()
    if args.table == "legacy":
        print_legacy()
    elif args.table == "final":
        print_final()
    else:
        print_published(args.table)
