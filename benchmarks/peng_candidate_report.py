"""Freeze one candidate per Peng group using OOF scores, then evaluate the recorded plan."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.peng_candidates import CANDIDATES

METRICS = ["macro_rmse_pp", "macro_mape_pct"]


def freeze(root):
    scores, plans = {}, {}
    for model in CANDIDATES:
        folder = root / model
        scores[model] = pd.read_csv(folder / "validation.csv").set_index(["group", "weight"], verify_integrity=True)
        plans[model] = json.loads((folder / "selection.json").read_bytes())
    groups = list(plans[CANDIDATES[0]])
    if len(groups) != 11 or any(set(plan) != set(groups) for plan in plans.values()):
        raise ValueError("Expected all eleven Peng groups in every validation lock")
    selected = {}
    for group in groups:
        baseline = plans[CANDIDATES[0]][group]["baseline"]
        best = 1.
        choice = {"candidate": "baseline", "plan": baseline, "oof_relative_error": 1.}
        for model in CANDIDATES:
            recipes = plans[model][group]
            if recipes["baseline"] != baseline:
                raise ValueError(f"Different baseline in {group}")
            plan = recipes["selected"]
            weight = plan["weights"].get(model, 0.)
            if weight == 0:
                continue
            costs = scores[model].loc[group]
            current = costs.loc[weight].to_numpy() / costs.loc[0.].to_numpy()
            if np.all(current < 1.) and current.mean() < best:
                best = float(current.mean())
                choice = {"candidate": model, "plan": plan, "oof_relative_error": best}
        selected[group] = choice
    path = root / "winner.json"
    if path.exists() and json.loads(path.read_bytes()) != selected:
        raise ValueError("Cannot overwrite a different validation lock")
    path.write_text(json.dumps(selected, indent=2), encoding="utf8")


def report(root):
    choices = json.loads((root / "winner.json").read_bytes())
    rows = []
    for model in CANDIDATES:
        folder = root / model
        scores = pd.read_csv(folder / "test_by_seed.csv")
        if set(scores.group) != set(choices):
            raise ValueError(f"Test groups differ from the validation lock for {model}")
        weights = json.loads((folder / "selection.json").read_bytes())
        for group, data in scores.groupby("group"):
            by_seed = data.set_index(["seed", "model"], verify_integrity=True)
            selected = by_seed.xs("selected", level="model")
            baseline = by_seed.xs("baseline", level="model")
            if set(selected.index) != set(range(5)) or not selected.scored_rows.equals(baseline.scored_rows):
                raise ValueError(f"Unpaired evaluation for {group} {model}")
            row = {"group": group, "candidate": model, "weight": weights[group]["selected"]["weights"].get(model, 0.)}
            for metric in METRICS:
                row["baseline_" + metric] = baseline[metric].median()
                row["blend_" + metric] = selected[metric].median()
                row["single_" + metric] = by_seed.xs(model, level="model")[metric].median()
            rows.append(row)
    data = pd.DataFrame(rows)
    data.to_csv(root / "all_candidates.csv", index=False)
    results = []
    for group, entry in choices.items():
        name = entry["candidate"]
        source = CANDIDATES[0] if name == "baseline" else name
        row = data[(data.group == group) & (data.candidate == source)].iloc[0]
        result = {"group": group, "candidate": name, "weight": 0. if name == "baseline" else row.weight}
        for metric in METRICS:
            result["baseline_" + metric] = row["baseline_" + metric]
            result["selected_" + metric] = row[("baseline_" if name == "baseline" else "blend_") + metric]
        results.append(result)
    outcome = pd.DataFrame(results).set_index("group")
    paper = pd.read_csv(root / CANDIDATES[0] / "summary.csv").set_index("group")
    outcome["paper_rmse_pp"] = paper.loc[outcome.index, "paper_rmse_pp"]
    outcome.to_csv(root / "comparison.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "report"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.root)
    else:
        report(args.root)
