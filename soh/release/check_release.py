"""Check committed benchmark artifacts without model weights or raw data."""

import ast
import csv
import gzip
import hashlib
import json
import math
import re
from statistics import mean, median
from xml.etree import ElementTree
from zipfile import ZipFile
from soh.release.xjtu_readme import format_number, heldout_rows, update_xjtu_readmes

from soh.release.summary import (
    ncm_regime_lines,
    read_best_observed,
    read_final,
    read_replay_recipes,
    table71_lines,
)
from soh.constants import (
    CHECK_RELEASE_EPSILON as EPSILON,
    CHECK_RELEASE_REPO as REPO,
    CHECK_RELEASE_SCOPES as SCOPES,
    MAX_ENSEMBLE_MODELS as MODEL_LIMIT,
    PROCESSED_RESULTS as ROOT,
    SUPERVISOR_REPORT_NAME,
)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def equal(left, right):
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=EPSILON)


def check_comparison(final):
    prior_rows = read_rows(ROOT / "neural_benchmark" / "same_features.csv")
    prior = {row["label"]: row for row in prior_rows}
    verify(len(final) == len(prior_rows) == len(prior) == 11, "Wrong cohort count")
    verify([row["label"] for row in final] == list(prior), "Wrong cohort labels or order")
    minima = {}
    for row in read_rows(ROOT / "published_table71.csv"):
        key = (row["dataset"], row["group"], row["metric"].lower())
        minima[key] = min(minima.get(key, math.inf), float(row["converted_value"]))
    fresh = {(r["run"], r["label"]): r for r in read_rows(ROOT / "full_history" / "selected_results.csv")}
    guard_dir = ROOT / "history_guard"
    guard = {r["label"]: r for r in read_rows(guard_dir / "smoothing_candidates.csv") if r["recipe"] == "selected_smoothing"}
    seen_dev, seen_test = set(), set()
    splits = json.loads((ROOT / "full_history" / "folds.json").read_text(encoding="utf-8"))
    verify(set(splits) == set(prior), "Unexpected cohorts in the split inventory")
    for row in final:
        label = row["label"]
        old = prior[label]
        source = row["source"]
        if source == "previous_full_history":
            original = old
            verify(old["track"] == "Полная история", f"{label}: expected full history")
        elif source == "history_guard":
            original = guard[label]
            payload = (guard_dir / f"{label}_selection.json").read_bytes()
            lock = json.loads(payload)
            verify(hashlib.sha256(payload).hexdigest() == row["locked_sha256"], f"{label}: smoothing lock changed")
            verify(lock["folds"] == splits[label]["validation_folds"], f"{label}: smoothing folds changed")
            verify(lock["guard_policy_chosen_after_exploration"], f"{label}: missing selection provenance")
        else:
            original = fresh[source, label]
        verify(row["locked_sha256"] == original["locked_sha256"], f"{label}: result provenance mismatch")
        for count in ("test_cells", "matched_rows"):
            verify(row[count] == old[count] == original[count], f"{label}: inconsistent {count}")
        below, improved, preserved = True, True, True
        for metric in SCOPES:
            new = float(row[f"new_{metric}"])
            previous = float(row[f"previous_{metric}"])
            paper = float(row[f"paper_{metric}"])
            exact = float(row[f"exact_paper_{metric}"])
            verify(math.isfinite(new) and new >= 0, f"{label}: invalid {metric}")
            verify(equal(new, original[f"author_{metric}"]), f"{label}: {metric} differs from source experiment")
            verify(equal(previous, old[f"author_{metric}"]), f"{label}: previous {metric} differs")
            verify(equal(paper, minima[old["dataset"], old["group"], metric]), f"{label}: article minimum differs")
            verify(equal(exact, old[f"workbook_{metric}"]), f"{label}: exact article minimum differs")
            for reference, threshold in (("paper", paper), ("previous", previous)):
                gain = row[f"improvement_against_{reference}_{metric}_pct"]
                verify(equal(gain, 100 * (1 - new / threshold)), f"{label}: wrong {metric} change")
            below &= new < min(paper, exact)
            preserved &= new <= previous + EPSILON
            improved &= new < previous - EPSILON
        for column, correct in (("both_below_paper", below), ("both_at_least_previous", preserved),
                                ("both_better_previous", improved), ("meets_proposed_criterion", below and preserved)):
            verify(row[column] == str(correct), f"{label}: incorrect {column}")
        dev = splits[label]["validation_folds"]
        test = splits[label]["test_cells"]
        verify(set(dev.values()) == {1, 2, 3} and len(set(test)) == len(test) == int(row["test_cells"]),
               f"{label}: invalid folds or test count")
        verify(set(dev).isdisjoint(test), f"{label}: test battery appears in development folds")
        verify((set(dev) | set(test)).isdisjoint(seen_dev | seen_test), f"{label}: duplicate battery across cohorts")
        seen_dev.update(dev)
        seen_test.update(test)
    return len(seen_dev), len(seen_test)


def check_ncm():
    root = ROOT / "pi_ekan"
    selection = json.loads((root / "ncm_refresh_selection.json").read_text(encoding="utf-8"))
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    for part, count in (("train", 19), ("validation", 5), ("test", 6)):
        key = f"{part}_cells"
        verify(selection[key] == protocol[key] and len(set(protocol[key])) == count, f"NCM {part} mismatch")
    roles = [cell for part in ("train", "validation", "test") for cell in protocol[f"{part}_cells"]]
    verify(len(set(roles)) == len(roles), "NCM cells overlap between splits")
    verify("R2.5_battery-3" not in roles, "NCM includes the PS-BO reference battery in a split")
    verify(protocol["test_rows"] == 2536 and protocol["author_label_parity_runs"] == 10, "NCM archive changed")
    archive = read_rows(root / "article_runs.csv")
    for model in ("PI-EKAN", "EKAN"):
        runs = [row for row in archive if row["model"] == model]
        verify(sorted(int(row["run"]) for row in runs) == list(range(1, 11)), f"NCM {model}: wrong archive runs")
        verify(all(int(row["rows"]) == protocol["test_rows"] and row["exact_paired_labels"] == "True"
                   and row["same_test_cells"] == "True" for row in runs), f"NCM {model}: test parity differs")
        if model == "PI-EKAN":
            article_means = {m: math.fsum(float(row[m]) for row in runs) / len(runs) for m in SCOPES}
            verify(round(article_means["rmse"], 3) == 0.715 and round(article_means["mape"], 3) == 0.594,
                   "NCM archive run means differ from the reported PI-EKAN scores")
    results = read_rows(root / "ncm_refresh_comparison.csv")
    for track, detail in selection["tracks"].items():
        scores = detail["validation"]
        weights = detail["weights"]
        verify(set(weights) <= set(scores) and all(0 <= w <= 1 for w in weights.values())
               and equal(sum(weights.values()), 1), f"NCM {track} blend weights invalid")
        floors = {m: min(score[m] for score in scores.values()) for m in SCOPES}
        best = min(scores, key=lambda name: max(scores[name][m] / floors[m] for m in SCOPES))
        published = [row["model"] for row in results if row["track"] == track and row["selection"] == "validation_best"]
        verify(detail["best"] == best and published == [best], f"NCM {track} validation selection differs")
    baseline = {row["model"]: row for row in read_rows(root / "metrics_ensembles.csv")}
    for row in results:
        for metric in SCOPES:
            value = float(row[metric])
            verify(math.isfinite(value) and value > 0, f"Invalid NCM {metric} for {row['model']}")
            if row["track"] == "author_archive":
                verify(math.isclose(value, float(baseline[row["model"]][metric]), abs_tol=1e-6, rel_tol=0),
                       f"NCM archive recomputation changed {metric} for {row['model']}")


    full = json.loads((root / "ncm_full_history_selection.json").read_text(encoding="utf-8"))
    verify(full["input_history"] == "full_record" and full["test_rows"] == protocol["test_rows"],
           "NCM full-history protocol or test size differs")
    for part in ("train", "validation", "test"):
        key = f"{part}_cells"
        verify(full[key] == protocol[key], f"NCM full-history {part} cells differ")
    verify(full["seeds"] == protocol["seeds"], "NCM full-history seed set differs")
    for name, model in full["models"].items():
        verify([item["seed"] for item in model["training"]] == full["seeds"],
               f"Incomplete NCM training records for {name}")
    scores = full["validation"]
    weights = full["weights"]
    verify(set(weights) <= set(scores) and all(0 <= w <= 1 for w in weights.values())
           and equal(sum(weights.values()), 1), "NCM full-history blend weights invalid")
    floors = {m: min(score[m] for score in scores.values()) for m in SCOPES}
    best = min(scores, key=lambda name: max(scores[name][m] / floors[m] for m in SCOPES))
    results = read_rows(root / "ncm_full_history_comparison.csv")
    verify(full["best"] == best and [r["model"] for r in results if r["selection"] == "validation_best"] == [best],
           "NCM full-history selection differs")
    for row in results:
        for metric in SCOPES:
            value = float(row[metric])
            verify(math.isfinite(value) and value > 0, f"Invalid NCM full-history {metric} for {row['model']}")
            if row["selection"] == "author_archive":
                verify(math.isclose(value, float(baseline[row["model"]][metric]), abs_tol=1e-6, rel_tol=0),
                       f"NCM full-history recomputation changed {metric} for {row['model']}")

    smooth = json.loads((root / "ncm_record_smoothing_selection.json").read_text(encoding="utf-8"))
    verify(smooth["input_history"] == "full_record" and smooth["test_rows"] == protocol["test_rows"],
           "NCM whole-record smoothing protocol differs")
    for part in ("validation", "test"):
        key = f"{part}_cells"
        verify(smooth[key] == protocol[key], f"NCM whole-record smoothing {part} cells differ")
    weights = smooth["weights"]
    verify(set(weights) == set(smooth["models"]) and equal(sum(weights.values()), 1)
           and all(0 <= weight <= 1 for weight in weights.values()), "Invalid smoothing blend weights")

    payload = (root / "ncm_compact_selection.json").read_bytes()
    compact = json.loads(payload)
    digest = hashlib.sha256(payload).hexdigest()
    verify(compact["max_models"] == MODEL_LIMIT and compact["test_rows"] == protocol["test_rows"],
           "NCM compact budget or test count differs")
    for part in ("train", "validation", "test"):
        key = f"{part}_cells"
        verify(compact[key] == protocol[key], f"NCM compact {part} cells differ")
    results = read_rows(root / "ncm_compact_comparison.csv")
    verify(len(results) == len(compact["recipes"]) and {row["recipe"] for row in results} == set(compact["recipes"]),
           "NCM compact recipes differ")
    checkpoints = set()
    for row in results:
        verify(row["locked_sha256"] == digest, f"{row['recipe']}: NCM selection lock changed")
        recipe = compact["recipes"][row["recipe"]]
        weights = recipe["weights"]
        verify(1 <= len(weights) == recipe["models"] == int(row["models"]) <= MODEL_LIMIT,
               f"{row['recipe']}: NCM compact budget exceeded")
        verify(all(0 < w <= 1 for w in weights.values()) and equal(sum(weights.values()), 1),
               f"{row['recipe']}: invalid compact weights")
        verify(all(math.isfinite(float(row[m])) and float(row[m]) > 0 for m in SCOPES),
               f"{row['recipe']}: invalid compact metrics")
        checkpoints.update(name for name in weights if " seed " in name)
    hashes = compact["checkpoint_sha256"]
    verify(set(hashes) == checkpoints and all(re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()),
           "NCM compact checkpoint hashes differ")
    profile = compact["recipes"]["profile_blend"]["weights"]
    verify(profile["ProfileCurveNeighbor3 + past11"] >= compact["profile_min_weight"] - EPSILON,
           "NCM compact blend lost the full-profile branch")

    validate_regime_comparison(root, protocol, compact, digest, baseline, {row["recipe"]: row for row in results})


def validate_regime_comparison(root, protocol, compact, compact_digest, baseline, compact_results):
    payload = (root / "ncm_regime_selection.json").read_bytes()
    lock = json.loads(payload)
    digest = hashlib.sha256(payload).hexdigest()
    verify(lock["source_compact_sha256"] == compact_digest and lock["test_rows"] == protocol["test_rows"],
           "NCM regime comparison differs from the compact benchmark")
    for part in ("train", "validation", "test"):
        key = f"{part}_cells"
        verify(lock[key] == protocol[key], f"NCM regime comparison {part} cells differ")
    specialist = lock["specialist_3c"]
    members = set(specialist["smooth_weights"]) | set(specialist["other_weights"])
    for spec, source in (("smooth_weights", "smooth_record"), ("other_weights", "profile_blend")):
        verify(specialist[spec] == compact["recipes"][source]["weights"],
               f"NCM 3C specialist source weights differ for {spec}")
    verify(lock["checkpoint_sha256"] == {name: compact["checkpoint_sha256"][name] for name in members
                                         if " seed " in name}, "NCM 3C specialist checkpoint hashes differ")
    if specialist["selected"] != "none":
        members.add("3C residual Ridge")
    verify(members == set(specialist["portfolio"]) and len(members) <= lock["max_models"] == MODEL_LIMIT,
           "NCM 3C specialist exceeds the shared model budget")
    verify(specialist["train_cells"] == sorted(cell for cell in lock["train_cells"] if cell.startswith("3C_")),
           "NCM 3C specialist trained on unexpected batteries")
    reference = specialist["validation"]["none"]
    chosen = min(specialist["validation"], key=lambda name: sum(
        specialist["validation"][name][m] / reference[m] for m in SCOPES))
    verify(specialist["selected"] == chosen, "NCM 3C specialist does not match the validation choice")

    results = read_rows(root / "ncm_regime_comparison.csv")
    indexed = {(row["model"], row["regime"]): row for row in results}
    sizes = {"2C": (2, 809), "3C": (2, 572), "R2.5": (2, 1155), "NCM": (6, 2536)}
    models = ("ReCharge 3C specialist", "ReCharge regime", "ReCharge compact", "PI-EKAN", "EKAN")
    verify(len(results) == len(indexed) and set(indexed) == {(m, r) for m in models for r in sizes},
           "Invalid NCM regime result grid")
    cell_scores = read_rows(root / "ncm_regime_per_cell.csv")
    by_cell = {(row["model"], row["cell"]): row for row in cell_scores}
    test_cells = protocol["test_cells"]
    verify(len(cell_scores) == len(by_cell) and set(by_cell) == {(m, c) for m in models for c in test_cells},
           "Invalid NCM per-cell result grid")
    for cell in test_cells:
        counts = {int(by_cell[model, cell]["test_rows"]) for model in models}
        verify(len(counts) == 1 and min(counts) > 0, f"{cell}: different test rows across models")
    for row in cell_scores:
        verify(row["locked_sha256"] == digest, f"{row['cell']}: wrong NCM per-cell selection lock")
        verify(all(math.isfinite(float(row[m])) and float(row[m]) >= 0 for m in ("mae", *SCOPES)),
               f"{row['cell']}: invalid per-cell errors")

    for model in models:
        for regime, (count, total) in sizes.items():
            row = indexed[model, regime]
            cells = [by_cell[model, c] for c in test_cells if regime == "NCM" or c.startswith(regime + "_")]
            verify(row["locked_sha256"] == digest and (
                int(row["test_cells"]), int(row["test_rows"])) == (count, total),
                f"{model}: NCM regime lock or row count differs")
            verify(len(cells) == count and sum(int(c["test_rows"]) for c in cells) == total,
                   f"{model}: NCM {regime} per-cell row count differs")
            mean_square = sum(int(c["test_rows"]) * float(c["rmse"]) ** 2 for c in cells) / total
            verify(equal(math.sqrt(mean_square), row["rmse"]), f"{model}: NCM {regime} RMSE differs by cell")
            for metric in ("mae", "mape"):
                pooled = sum(int(c["test_rows"]) * float(c[metric]) for c in cells) / total
                verify(equal(pooled, row[metric]), f"{model}: NCM {regime} {metric} differs by cell")
    for model, ref in (("PI-EKAN", baseline["PI-EKAN (author archive)"]),
                       ("EKAN", baseline["EKAN (author archive)"]),
                       ("ReCharge compact", compact_results["profile_blend"])):
        verify(all(math.isclose(float(indexed[model, "NCM"][m]), float(ref[m]), abs_tol=1e-6, rel_tol=0)
                   for m in SCOPES), f"{model}: regime report did not reproduce its baseline")


def check_liu_compact():
    root = ROOT / "full_history" / "compact_five"
    folds = json.loads((ROOT / "full_history" / "folds.json").read_text(encoding="utf-8"))
    teachers = json.loads((ROOT / "full_history" / "displayed_recipe_components.json").read_text(encoding="utf-8"))
    for row in read_rows(root / "comparison.csv"):
        label = row["label"]
        payload = (root / f"{label}.json").read_bytes()
        lock = json.loads(payload)
        weights = json.loads(row["weights_pct"])
        verify(hashlib.sha256(payload).hexdigest() == row["locked_sha256"], f"{label}: compact lock changed")
        verify(lock["folds"] == folds[label]["validation_folds"] and lock["input_history"] == "full_record",
               f"{label}: compact split or history differs")
        count = len(weights) + int(lock["calibration"] is not None)
        verify(1 <= count == int(row["model_count"]) <= lock["max_models"] == MODEL_LIMIT
               and sum(weights.values()) == 100 and all(w > 0 for w in weights.values()),
               f"{label}: invalid compact weights or model count")
        verify(lock["subsets"][0]["weights_pct"] == weights, f"{label}: compact weights differ")
        if lock["selection_target"] == "archived_teacher_oof":
            verify(lock["teacher_recipe"] == teachers[label]["recipe"]
                   and lock["teacher_weights_pct"] == teachers[label]["weights_pct"],
                   f"{label}: teacher recipe differs")


def check_final_replay(final):
    replay = ROOT / "final_replay"
    liu = read_rows(replay / "liu.csv")
    observed = read_replay_recipes()
    refit = {"XJTU_B3", "TJU_B2", "TJU_B3", "MIT", "HUST"}
    for run, published, reference in zip(liu, observed, final, strict=True):
        label = run["label"]
        verify(label == published["label"] == reference["label"], "Liu final replay order differs")
        verify(int(run["test_batteries"]) == published["test_cells"]
               and int(run["matched_cycles"]) == published["matched_rows"]
               and int(run["scored_cycles"]) == published["matched_rows"] - published["test_cells"] + 1,
               f"{label}: Liu final replay test coverage differs")
        verify(run["recipe"] == published["recipe"] and int(run["model_count"]) == published["model_count"],
               f"{label}: Liu final replay model differs")
        expected_mode = "fixed_recipe_refit" if label in refit else "frozen_predictions"
        verify(run["replay_mode"] == expected_mode and re.fullmatch(r"[0-9a-f]{64}", run["selection_sha256"]),
               f"{label}: missing replay provenance")
        for metric in SCOPES:
            measured = float(run[f"recharge_{metric}"])
            paper = float(run[f"paper_{metric}"])
            workbook = float(run[f"workbook_{metric}"])
            checkpoint = float(run[f"checkpoint_{metric}"])
            verify(math.isclose(measured, published[metric], abs_tol=1e-6, rel_tol=0)
                   and equal(paper, published[f"paper_{metric}"])
                   and equal(workbook, reference[f"exact_paper_{metric}"])
                   and math.isfinite(checkpoint) and checkpoint > 0
                   and equal(100 * (1 - measured / paper), run[f"improvement_{metric}_pct"]),
                   f"{label}: invalid {metric} in final replay")

    lock = (replay / "yohannes_selection.json").read_bytes()
    selection = json.loads(lock)
    prior = json.loads((ROOT / "pi_ekan/ncm_regime_selection.json").read_bytes())
    for field in ("train_cells", "validation_cells", "test_cells", "test_rows", "checkpoint_sha256",
                  "specialist_3c"):
        verify(selection[field] == prior[field], f"NCM replay differs on {field}")
    digest = hashlib.sha256(lock).hexdigest()
    observed_ncm = read_rows(replay / "yohannes.csv")
    expected_ncm = read_rows(ROOT / "pi_ekan/ncm_regime_comparison.csv")
    for run, published in zip(observed_ncm, expected_ncm, strict=True):
        verify(all(run[field] == published[field] for field in ("model", "regime", "test_cells", "test_rows"))
               and run["locked_sha256"] == digest
               and all(math.isclose(float(run[m]), float(published[m]), abs_tol=1e-6, rel_tol=0)
                       for m in SCOPES), "NCM final replay differs")
    fresh = read_rows(replay / "yohannes_refit.csv")
    verify({r["seed"] for r in fresh} == {"43", "44", "52"} and len(fresh) == 3,
           "NCM replay must retrain all three selected Transformer seeds")
    for run in fresh:
        verify(0 <= float(run["max_prediction_delta"]) <= 1e-6
               and all(math.isclose(float(run[f"archive_{m}"]), float(run[f"refit_{m}"]),
                                    abs_tol=1e-6, rel_tol=0) for m in SCOPES),
               f"NCM Transformer seed {run['seed']} differs")


def check_presentations(final):
    readme = (REPO / "BENCHMARKS.md").read_text(encoding="utf-8")
    for name, expected in (("benchmark-table", table71_lines()), ("ncm-regime-table", ncm_regime_lines())):
        block = readme.split(f"<!-- {name}:start -->", 1)[1].split(f"<!-- {name}:end -->", 1)[0]
        verify(block.strip().splitlines() == expected, f"README {name} table differs")

    best = read_best_observed()
    for row, base in zip(best, final, strict=True):
        label = row["label"]
        verify(label == base["label"], "Unexpected best-observed cohort order")
        verify(1 <= row["model_count"] <= MODEL_LIMIT, f"{label}: README compact budget exceeded")
        for metric in SCOPES:
            value = row[metric]
            gain = 100 * (1 - value / float(base[f"paper_{metric}"]))
            verify(math.isfinite(value) and value >= 0 and equal(row[f"gain_{metric}"], gain),
                   f"{label}: invalid README {metric} or relative change")

    notebook = json.loads((REPO / "Notebooks" / "PIKAN_table_7_1.ipynb").read_text(encoding="utf-8"))
    snapshots = []
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for stmt in ast.parse("".join(cell["source"])).body:
            if isinstance(stmt, ast.Assign) and any(isinstance(var, ast.Name) and var.id == "best_snapshot"
                                                    for var in stmt.targets):
                snapshots.append(list(csv.DictReader(ast.literal_eval(stmt.value).strip().splitlines())))
    verify(snapshots == [[{key: str(value) for key, value in row.items()} for row in best]],
           "Notebook snapshot differs from the public comparison")

    references = 0
    for markdown in REPO.rglob("*.md"):
        if any(part.startswith(".") or part in ("artifacts", "build", "dist")
               for part in markdown.relative_to(REPO).parts):
            continue
        for target in re.findall(r"\]\(([^)\s]+)\)", markdown.read_text(encoding="utf-8")):
            if target.startswith(("https://", "http://", "mailto:", "#")):
                continue
            path = target.split("#", 1)[0]
            verify((markdown.parent / path).exists(), f"{markdown.relative_to(REPO)}: missing {path}")
            references += 1
    return references


def check_peng_online():
    directory = ROOT / "architecture_search"
    summary = read_rows(directory / "peng_online_comparison.csv")
    by_cell = read_rows(directory / "peng_online_cells.csv")
    weights = read_rows(directory / "peng_causal_weights.csv")
    verify(len(summary) == len({row["unit"] for row in summary}) == 11, "Peng unit count differs")
    verify(sum(int(row["cycles"]) for row in summary) == 68119, "Peng test cycle count differs")
    verify(sum(int(row["test_cells"]) for row in summary) == 82, "Peng test cell count differs")
    for row in summary:
        unit = row["unit"]
        blend = [w for w in weights if w["unit"] == unit]
        verify(0 < len(blend) <= MODEL_LIMIT and equal(sum(float(w["weight"]) for w in blend), 1),
               f"Invalid blend in {unit}")
        for name in ("original", "causal", "tabpfn"):
            selected = [r for r in by_cell if r["unit"] == unit and r["model"] == name]
            keys = {(r["seed"], r["cell"]) for r in selected}
            verify(len(keys) == len(selected) == 5 * int(row["test_cells"]), f"Invalid cell keys in {unit}/{name}")
            for metric in ("rmse_pp", "mape_pct"):
                seeds = [mean(float(r[metric]) for r in selected if int(r["seed"]) == s) for s in range(5)]
                verify(equal(median(seeds), row[f"{name}_{metric}"]), f"Wrong {metric} in {unit}/{name}")


def check_peng_physics(root=ROOT):
    """Reconcile the 19 physical variants and four filter controls at the same group/seed keys."""
    physics = root / "peng_physics_final"
    damage = root / "peng_damage_filter"
    reference = {r["unit"]: r for r in read_rows(root / "full_suite/peng_article_refit.csv")}
    plans = json.loads((physics / "plans.json").read_bytes())
    filters = json.loads((damage / "plans.json").read_bytes())
    protocol = json.loads((damage / "protocol.json").read_bytes())
    seeds = protocol["seeds"]
    verify(len(reference) == 11 and reference.keys() == plans.keys() == filters.keys() and seeds == list(range(5)),
           "Wrong Peng physics groups, seeds or validation plans")
    models = {"neighbour_transfer", "pohlmann_gp", "additive_charge_gp", "exposure_damage",
              "neural_exposure", "physical_mean_gp"}
    methods = models | {m + "_alone" for m in models} | {
        "holt", "selected", "temporal", "bias", "observer", "exposure_without_recovery", "exposure_unconstrained"}
    columns = ("macro_rmse_pp", "macro_mape_pct")

    def scores(path, methods):
        table = {}
        rows = read_rows(path)
        verify(rows and rows[0].keys() == {"group", "seed", "method", "scored_rows", *columns},
               f"{path}: unexpected score columns")
        for r in rows:
            key = r["group"], int(r["seed"]), r["method"]
            values = tuple(float(r[c]) for c in columns)
            verify(key not in table and all(math.isfinite(v) and v >= 0 for v in values),
                   f"{path.name}: duplicate key or invalid error at {key}")
            verify(r["group"] in reference and int(r["scored_rows"]) == int(reference[r["group"]]["test_cycles"]),
                   f"{path.name}: test cycle count differs at {key}")
            table[key] = values
        verify(table.keys() == {(g, s, m) for g in reference for s in seeds for m in methods},
               f"{path}: missing or unexpected group, seed or method")
        return table

    def compare(values, expected, label):
        verify(all(equal(a, b) for a, b in zip(values, expected, strict=True)), f"Peng {label}: metrics differ")

    def medians(table, group, method):
        return tuple(median(v) for v in zip(*(table[group, s, method] for s in seeds), strict=True))

    experiments = scores(physics / "by_seed.csv", methods)
    final = scores(damage / "by_seed.csv", {"base", "selected"})
    controls = scores(damage / "controls_by_seed.csv", {"base", "selected", "free_level", "gain_matched_ema"})
    comparison = read_rows(physics / "comparison.csv")
    verify(len(comparison) == len(reference) and {r["group"] for r in comparison} == reference.keys(),
           "Incomplete Peng physics comparison")
    for r in comparison:
        group = r["group"]
        plan = plans[group]
        winner = plan["selected"]
        verify(plan.keys() == models | {"base", "selected", "bias", "temporal", "observer"},
               f"{group}: incomplete physical selection plan")
        risks = {"holt": 0., **{m: p["risk"] for m, p in plan.items() if m not in ("base", "selected")}}
        verify(all(math.isfinite(v) for v in risks.values()) and winner == r["choice"] and
               risks[winner] == min(risks.values()), f"{group}: wrong validation winner")
        compare((r["author_rmse"], r["author_mape"]),
                (reference[group]["refit_rmse_pp"], reference[group]["refit_mape_pct"]), f"{group} author")
        for method in methods:
            prefix = "filter" if method == "holt" else method
            compare(medians(experiments, group, method), (r[prefix+"_rmse"], r[prefix+"_mape"]), f"{group}/{method}")
        params, risk = filters[group]["params"], filters[group]["risk"]
        verify((params is None and risk == 0) or (params in protocol["grid"] and risk < 0),
               f"{group}: invalid filter plan")
        for seed in seeds:
            best = experiments[group, seed, winner]
            compare(experiments[group, seed, "selected"], best, f"{group}/{seed} physical winner")
            compare(final[group, seed, "base"], best, f"{group}/{seed} filter baseline")
            for method in ("base", "selected"):
                compare(controls[group, seed, method], final[group, seed, method], f"{group}/{seed}/{method}")
            if params is None:
                for method in ("selected", "free_level", "gain_matched_ema"):
                    compare(controls[group, seed, method], best, f"{group}/{seed}/{method} identity")

    summary = read_rows(damage / "by_group.csv")
    verify(len(summary) == 2 * len(reference) and
           {(r["group"], r["method"]) for r in summary} == {(g, m) for g in reference for m in ("base", "selected")},
           "Incomplete Peng filter summary")
    for r in summary:
        compare(medians(final, r["group"], r["method"]), (r[c] for c in columns), f"{r['group']}/{r['method']} median")
    report = (damage / "README.md").read_text(encoding="utf-8").replace("**", "")
    labels = {"base": "Исходный ансамбль", "gain_matched_ema": "Обычная EMA",
              "selected": "Два состояния, уровень может только снижаться",
              "free_level": "Два состояния, уровень может расти и снижаться"}
    for method, label in labels.items():
        means = [mean(v) for v in zip(*(medians(controls, g, method) for g in reference), strict=True)]
        displayed = " / ".join(f"{v:.6f}".replace(".", ",") for v in means)
        lines = [line for line in report.splitlines() if line.startswith(f"| {label} |")]
        verify(len(lines) == 1 and lines[0].endswith(f"| {displayed} |"), f"Wrong reported Peng average for {method}")


def check_full_run():
    directory = ROOT / "full_suite"
    by_seed = read_rows(directory / "peng_cell_by_seed.csv")
    summary = read_rows(directory / "peng_cell_medians.csv")
    records = {(r["unit"], r["model"], int(r["seed"])): r for r in by_seed}
    keys = {(r["unit"], r["model"]) for r in summary}
    verify(len(by_seed) == len(records) == 165 and len(summary) == len(keys) == 33,
           "Missing Peng stacking unit, model or seed")
    models = {"heldout_single", "heldout_blend", "cell_stack"}
    tuned = {r["unit"]: r for r in read_rows(ROOT / "architecture_search/peng_tuned_comparison.csv")}
    verify(keys == {(g, m) for g in tuned for m in models}, "Unexpected Peng comparison roster")
    locks = json.loads((directory / "peng_cell_weights.json").read_bytes())
    verify(len(locks) == len(tuned) == len({r["unit"] for r in locks}) == 11, "Wrong number of frozen stacking plans")
    for plan in locks:
        w = list(plan["models"].values())
        verify(plan["unit"] in tuned and 1 <= len(w) <= MODEL_LIMIT and min(w) > 0 and equal(sum(w), 1),
               "Invalid frozen stacking plan")
    for row in summary:
        unit, model = row["unit"], row["model"]
        for key in ("macro_rmse_pp", "macro_mape_pct"):
            values = [float(records[unit, model, seed][key]) for seed in range(5)]
            verify(all(math.isfinite(v) and v >= 0 for v in values) and equal(median(values), row[key]),
                   f"{unit}/{model}: incorrect summary {key}")
            if model != "cell_stack":
                field = model.removeprefix("heldout_") + "_" + key.removeprefix("macro_")
                verify(math.isclose(float(tuned[unit][field]), median(values), abs_tol=2e-7, rel_tol=0),
                       f"{unit}: published stacking comparison disagrees with refit metrics")
    matched = read_rows(directory / "matched_modes.csv")
    verify(len({(r["group"], r["mode"], r["role"]) for r in matched}) == len(matched) == 66,
           "Missing or duplicate paired refit")
    by_group = {}
    for row in matched:
        by_group.setdefault(row["group"], set()).add((int(row["test_cells"]), int(row["scored_rows"])))
    verify(len(by_group) == 11 and all(len(counts) == 1 for counts in by_group.values()),
           "Different populations across matched modes")
    makeups = read_rows(ROOT / "yohannes_chemistries/summary.csv")
    verify(len(makeups) == len({(r["dataset"], r["mode"]) for r in makeups}) == 24,
           "Yohannes requires eight chemistries and three operating points")
    archive = read_rows(ROOT / "yohannes_chemistries/matched_offline.csv")
    verify(len(archive) == len({r["dataset"] for r in archive}) == 8 and all(
        r["exact_test_labels"] == "True" and float(r["max_abs_checkpoint_diff"]) < 3e-6 for r in archive
    ), "Yohannes archive inputs or predictions differ")
    controls = read_rows(directory / "controls.csv")
    verify({r["control"] for r in controls} == {"scaler","original","causal","penalty","views","liu","yohannes"} and
           len(controls) == 7, "Missing fixed control")
    for r in controls:
        within = max(float(r["max_rmse_change_pp"]), float(r["max_mape_change_pct"])) <= 1e-6
        verify(str(within) == r["reproduced_within_1e_6"], "Control drift flag inconsistent with measured drift")
    originals = read_rows(ROOT / "author_refit/metrics.csv")
    verify(len(originals) == len({(r["author"], r["group"]) for r in originals}) == 26 and
           all(int(r["seed"]) == 42 and 1 <= int(r["best_epoch"]) <= int(r["epochs"]) for r in originals),
           "Incomplete or inconsistent original refits")
    wang = read_rows(ROOT / "author_refit/wang_archive_runs.csv")
    verify(len(wang) == len({(r["group"], int(r["experiment"])) for r in wang}) == 110, "Incomplete Wang archive")
    tabs = read_rows(ROOT / "peng_tabm/summary.csv")
    verify(len(tabs) == len({(r["unit"], r["model"]) for r in tabs}) == 77, "Incomplete TabM comparison")
    plans = {r["unit"]: r for r in json.loads((ROOT / "peng_tabm/weights.json").read_bytes())}
    comparators = read_rows(directory / "online_authors.csv")
    groups = {r["group"] for r in originals if r["author"] == "liu"}
    verify(len(comparators) == 33 and {(r["group"], r["author"]) for r in comparators}
           == {(g, a) for g in groups for a in ("liu", "wang", "pgkan")}, "Incomplete author comparison")
    for row in comparators:
        plan = plans[row["online_unit"]]
        verify(row["online_model"] == "new_cell_bagged" and json.loads(row["online_weights"]) == plan["cell_bagged"],
               "Mismatched ensemble in author comparison")
        reasons = {reason for present, reason in (
            (row["same_test_cells"] != "True", "different_full_test_rosters"),
            (int(row["test_cells_in_development"]) > 0, "test_cell_in_own_development"),
            (int(row["online_test_cells_in_author_development"]) > 0 or
             int(row["author_test_cells_in_online_development"]) > 0, "opposite_test_cells_used_for_development"),
            (int(row["shared_rows"]) == 0, "no_common_cycles"),
            (int(row["target_mismatches"]) > 0, "different_soh_targets")) if present}
        shared = not reasons
        verify(row["cell_identity"] == "dataset_relative_csv_path" and row["scored"] == str(shared)
               and set(filter(None, row["exclusion_reason"].split(";"))) == reasons,
               "Author comparison has inconsistent test rosters or target coverage")
        for metric in ("rmse_pp", "mape_pct"):
            for method in ("author", "online"):
                value = row[method + "_" + metric]
                verify((math.isfinite(float(value)) and float(value) >= 0) if shared else not value,
                       "Unexpected metric on author comparison")
    pooled = read_rows(ROOT / "author_refit/pgkan_online.csv")
    verify(len(pooled) == 4 and {r["group"] for r in pooled} == {"XJTU", "TJU", "MIT", "HUST"},
           "Incomplete pooled PGKAN comparison")
    for row in pooled:
        verify(0 < int(row["matched_cycles"]) <= int(row["all_csv_cycles"]), "Invalid PGKAN coverage")
        for key, metric in (("rmse", "rmse_pp"), ("mape", "mape_pct")):
            change = 100 * (1 - float(row["online_" + metric]) / float(row["author_" + metric]))
            verify(equal(change, row["gain_" + key + "_pct"]), "Incorrect PGKAN percentage change")
    check_supervisor_report(REPO / "benchmarks/reports" / SUPERVISOR_REPORT_NAME, REPO)


def check_supervisor_report(path, repo):
    with ZipFile(path) as doc:
        verify(doc.testzip() is None, f"Damaged Word report: {path.name}")
        root = ElementTree.fromstring(doc.read("word/document.xml"))
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    expected = []
    for group, cells, cycles, old_rmse, old_mape, new_rmse, new_mape in heldout_rows(repo):
        expected.append([group.removeprefix("XJTU-"), str(cells), f"{cycles:,}".replace(",", " "),
                         f"{format_number(old_rmse)} / {format_number(old_mape)}",
                         f"{format_number(new_rmse)} / {format_number(new_mape)}"])
    tables = {}
    for table in root.findall(".//w:tbl", ns):
        rows = [[" ".join("".join(cell.itertext()).split()) for cell in row.findall("w:tc", ns)]
                for row in table.findall("w:tr", ns)]
        if rows:
            tables.setdefault(rows[0][0], []).append(rows[1:])
    verify(tables.get("Режим XJTU") == [expected], "Word report: XJTU held-out test table differs from the release")
    experiments = repo / "experiments"

    def metric_pair(row, prefix=""):
        return " / ".join(format_number(float(row[prefix + key])) for key in ["rmse_pp", "mape_pct"])

    wang = {(r["variant"], r["endpoint"]): r for r in read_rows(
        experiments / "xjtu_wang_loss_ablation/results/summary.csv") if r["stage"] == "oof"}
    expected = [[label, metric_pair(wang[v, "wang"]), metric_pair(wang[v, "blend"])]
                for v, label in [("data", "Ошибка по наблюдениям"), ("dynamics", "+ динамика"),
                                 ("direction", "+ направление"), ("both", "+ оба штрафа")]]
    verify(tables.get("Функция потерь") == [expected], "Word report: Wang loss table differs from source")
    control, = (r for r in read_rows(experiments / "xjtu_unseen_regime/results/matched_control_mode.csv")
                if r["group"] == "macro")
    expected = [[label, *[format_number(float(control[prefix + key])) for key in ["rmse_pp", "mape_pct"]]]
                for prefix, label in [("seen_", "Есть другие батареи того же режима"),
                                      ("unseen_", "Режим целиком исключён")]]
    verify(tables.get("Режим оценочной батареи в обучении") == [expected], "Word report: regime transfer table differs from source")
    partial = experiments / "xjtu_partial_charge/results"
    coverage = {r["window"]: r for r in read_rows(partial / "coverage.csv")
                if (r["scope"], r["split"], r["regime"]) == ("common", "test", "ALL")}
    scores = {(r["window"], r["split"]): r for r in read_rows(partial / "metrics.csv")
              if (r["cohort"], r["regime"], r["model"]) == ("common", "ALL", "CatBoost")}
    expected = [[label, format_number(float(coverage[w]["time_median_s"]) / 60, 2),
                 metric_pair(scores[w, "development_oof"], "macro_"), metric_pair(scores[w, "test"], "macro_")]
                for w, label in [("q10", "0,10 А·ч"), ("q25", "0,25 А·ч"), ("q50", "0,50 А·ч"), ("full", "Вся стадия")]]
    verify(tables.get("Принятый заряд") == [expected], "Word report: partial charge table differs from source")


def main():
    mapping = ROOT / "neural_benchmark/b1_charge_curves"
    expected = json.loads((mapping / "selection.json").read_bytes())["alignment_sha256"]
    with gzip.open(mapping / "charge_alignment.csv.gz", "rb") as source:
        verify(hashlib.file_digest(source, "sha256").hexdigest() == expected, "B1 cycle mapping differs from the lock")
    final = read_final()
    dev, test = check_comparison(final)
    check_liu_compact()
    check_ncm()
    check_final_replay(final)
    check_peng_online()
    check_peng_physics()
    check_full_run()
    update_xjtu_readmes(REPO, check=True)
    links = check_presentations(final)
    print(f"Checked {len(final)} cohorts, {dev} development and {test} test batteries, {links} local Markdown links.")
    print("Final replays, Liu and NCM scores, Peng physics and filter results, README tables and the notebook snapshot match their sources.")
