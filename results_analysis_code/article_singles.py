"""Select one model on development batteries and score it on each article's paired test rows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.compare_online_authors import ONLINE_MODEL, compare
from results_analysis_code.peng_single_pool import validation_pool, test_winner
from soh.blend_selection import mix
from soh.constants import LIU_COHORTS, PROCESSED_RESULTS, TABLE71_BLENDS_NAMES
from soh.metrics import pooled_scores, summarize
from soh.peng import additive_gp
from soh.peng.charge_reference import CurrentEnsemble, postprocess, reference
from soh.peng.data import source_folds
from soh.peng.run_data import load_groups
from soh.yohannes.chemistry_data import FOLDERS


MACRO = ["macro_rmse_pp", "macro_mape_pct"]
KEY = ["cell", "cycle"]


def macro(frame, model, target="target"):
    result, _ = summarize(frame.index.get_level_values("cell").to_numpy(), frame[target].to_numpy(),
                          frame[model].to_numpy())
    return tuple(result[k] for k in MACRO)


def pooled(frame, model):
    return pooled_scores(frame.target, frame[model])


def select(ranked):
    if not ranked or not np.isfinite(list(ranked.values())).all():
        raise ValueError("Incomplete validation candidate scores")
    return min(ranked, key=lambda name: (*ranked[name], name))


def record(protocol, group, ranked, best, test_metrics, rows, aggregation, display=None):
    return dict(protocol=protocol, group=group, model=display or best, candidate_count=len(ranked),
                candidates=json.dumps(sorted(ranked)), validation_aggregation=aggregation,
                validation_rmse_pp=ranked[best][0], validation_mape_pct=ranked[best][1],
                rmse_pp=test_metrics[0], mape_pct=test_metrics[1], test_rows=rows)


def peng_and_matched(artifacts):
    current = CurrentEnsemble()
    references = pd.read_csv(PROCESSED_RESULTS / "full_suite/online_authors.csv")
    chemistry = {label: name if dataset == "TJU" else None for label, (dataset, _, name, _) in
                 zip(TABLE71_BLENDS_NAMES, LIU_COHORTS, strict=True)}
    for group in load_groups(artifacts):
        valid, incumbent, _ = current.validation(group)
        pool = validation_pool(artifacts, group, valid)
        ranked = {name: pooled(pool, name) for name in pool.columns.drop("target")}
        best = select(ranked)
        runs, predictions = [], []
        for seed, test in test_winner(artifacts, group, best):
            runs.append(macro(test, best))
            predictions.append(test[["target", best]].reset_index().rename(columns={"original_row": "cycle", best: ONLINE_MODEL}).assign(seed=seed))
        frame = pd.concat(predictions, ignore_index=True)
        if sorted(frame.seed.unique()) != list(range(5)) or frame.duplicated(["seed", *KEY]).any():
            raise ValueError(f"{group.name}: incomplete Peng test")
        # Reconstruct the historical comparator under its exact frozen recipe.
        anchor = current.anchors[group.name]
        if anchor["selected"] == "bias":
            splits = [(src, val, 0, manifest) for (src, val), manifest in zip(source_folds(group.train), group.folds, strict=True)]
            historical = reference(group, anchor, valid, splits)
            incumbent = postprocess(historical, valid, {"damage_filter": current.filters[group.name]["params"]})
        old_scores = pooled(valid.assign(archived=incumbent), "archived")
        yield dict(record("Peng · online", group.name, ranked, best, np.median(runs, axis=0), len(predictions[0]), "pooled_cycles"),
                   validation_rows=len(pool), our_val_rmse=old_scores[0], our_val_mape=old_scores[1])
        paired_weights = group.original["weights"]
        paired_dev = group.validation_frame(paired_weights, additive_gp.predictions)
        paired_dev["selected"] = mix(paired_dev, paired_weights)
        paired_val = pooled(paired_dev, "selected")
        retained = pd.read_csv(group.neural / "test_predictions.csv.gz").set_index(["seed", "cell", "original_row"], verify_integrity=True)
        for seed, holdout, _ in group.test_frames(paired_weights, additive_gp.predictions):
            archived = retained.xs(seed).reindex(holdout.index)
            np.testing.assert_allclose(holdout.target, archived.target, atol=1e-8, rtol=0)
            np.testing.assert_allclose(mix(holdout, paired_weights), archived.selected, atol=2e-6, rtol=0)
        for row in references[references.online_unit.eq(group.name) & references.author.isin(["liu", "wang"])].itertuples():
            relative = f"{row.author}/{row.group}/seed_42/predictions.csv.gz"
            files = [p for p in artifacts.glob("full_20261201*/" + relative)
                     if json.loads((p.parent / "protocol.json").read_bytes())["device"] == row.author_device]
            if len(files) != 1:
                raise ValueError(f"{row.author} {row.group}: expected one matching author refit")
            matched = compare(files[0].parent, group.reference, group.reference, row.group, frame,
                              {"cell_bagged": {best: 1}, "tabm": "tabm_raw"}, chemistry[row.group])
            if not matched["scored"] or matched["shared_rows"] != row.shared_rows:
                raise ValueError(f"{row.author} {row.group}: different paired cycles or targets")
            np.testing.assert_allclose([matched["author_rmse_pp"], matched["author_mape_pct"]],
                                       [row.author_rmse_pp, row.author_mape_pct], rtol=0, atol=1e-6)
            title = "Liu PIKAN · online" if row.author == "liu" else "Wang PINN · online"
            yield dict(record(title, row.group, ranked, best, (matched["online_rmse_pp"], matched["online_mape_pct"]),
                              row.shared_rows, "pooled_cycles"), validation_rows=len(pool),
                       our_val_rmse=paired_val[0], our_val_mape=paired_val[1])


def archived_neural(artifacts, published):
    archive = pd.read_csv(artifacts / "full_20261201_liu_offline_refit_final/liu_test_predictions.csv")
    validation = pd.read_csv(PROCESSED_RESULTS / "selections/matched_single_validation.csv")
    for row in published[published.protocol.isin(["Liu PIKAN (архив) · online", "Zhao PGKAN · online"])].itertuples():
        is_liu = row.protocol.startswith("Liu")
        folder = artifacts / "soh_liu_matched_neural_dec01" / row.group
        if not is_liu or not folder.is_dir():
            folder = artifacts / "soh_pgkan_neural_blends_dec01" / row.group
        widths = json.loads((folder / "blend.json").read_bytes())["widths"]
        grouped_zhao = not is_liu and row.group in ("XJTU", "TJU")
        base = artifacts / ("full_20261201_pgkan_online_cpu" if grouped_zhao else "soh_matched_modes_full_dec01")
        base = base / row.group / "online"
        selection = json.loads((base / "selection.json").read_bytes())
        ranking = pd.read_csv(base / "validation_ranking.csv").set_index("model", verify_integrity=True)
        valid = validation[validation.protocol.eq(row.protocol) & validation.group.eq(row.group)].set_index("model", verify_integrity=True)
        if set(valid.index) != set(ranking.index) | set(widths) or valid.validation_rows.nunique() != 1:
            raise ValueError(f"{row.group}: incomplete pooled validation")
        ranked = {name: tuple(metrics) for name, metrics in valid[["validation_rmse_pp", "validation_mape_pct"]].iterrows()}
        best = select(ranked)
        test = pd.read_csv(folder / "predictions.csv.gz").set_index(KEY, verify_integrity=True)
        if set(test.index.get_level_values("cell")) != set(selection["test_cells"]):
            raise ValueError(f"{row.group}: baseline and neural models have different test batteries")
        if best not in test and best == selection["model"]:
            previous = pd.read_csv(base / "test_predictions.csv").set_index(KEY, verify_integrity=True).loc[test.index]
            np.testing.assert_allclose(previous.target, test.target, atol=2.5e-7, rtol=0)
            test[best] = previous.prediction
        if is_liu:
            checkpoint = archive[archive.label.eq(row.group)].set_index(KEY, verify_integrity=True)
            pd.testing.assert_index_equal(test.index.sort_values(), checkpoint.index.sort_values())
            test["target_author"] = checkpoint.target.reindex(test.index)
        np.testing.assert_allclose(test.target_author, test.target, rtol=0, atol=2.5e-7)
        if len(test) != row.rows:
            raise ValueError(f"{row.protocol} {row.group}: different test rows")
        np.testing.assert_allclose(macro(test, "selected", "target_author"), [row.our_rmse, row.our_mape], atol=2e-6, rtol=0)
        display = f"{best} (ширина {widths[best]})" if best in widths else best
        yield dict(record(row.protocol, row.group, ranked, best, macro(test, best, "target_author"), len(test),
                          "pooled_cycles", display), validation_rows=int(valid.validation_rows.iloc[0]))


def yohannes(artifacts, published):
    offline = pd.read_csv(PROCESSED_RESULTS / "yohannes_chemistries/matched_offline.csv").set_index("dataset")
    for group in FOLDERS:
        for mode, title in [("online", "online · до заряда"), ("after_charge", "online · после заряда"), ("offline", "offline · ансамбль")]:
            title = "Yohannes · " + title
            directory = artifacts / ("yohannes_hnei_matched" if group == "NCM_LCO" and mode == "offline" else "yohannes_chemistry_refit")
            previous = directory / "blend_inputs"
            prefix = f"{group}_{mode}_"
            valid = pd.read_csv(previous / (prefix + "valid.csv.gz")).set_index(KEY, verify_integrity=True)
            names = list(valid.columns.drop("target"))
            widths = {}
            folder = artifacts / "soh_yohannes_online_neural_dec01" / group / mode
            if mode != "offline":
                widths = json.loads((folder / "blend.json").read_bytes())["widths"]
                for family, width in widths.items():
                    valid[family] = np.load(folder / f"{family}_{width}_oof.npy")
                names.extend(widths)
            ranked = {name: pooled(valid, name) for name in names}
            best = select(ranked)
            test = pd.read_csv(previous / (prefix + "test.csv.gz")).set_index(KEY, verify_integrity=True)
            if set(valid.index.get_level_values("cell")) & set(test.index.get_level_values("cell")):
                raise ValueError(f"Overlapping Yohannes validation/test batteries: {group} {mode}")
            if mode != "offline":
                aged = pd.read_csv(folder / "predictions.csv.gz").set_index(KEY, verify_integrity=True)
                pd.testing.assert_index_equal(test.index, aged.index)
                np.testing.assert_allclose(test.target, aged.target, atol=1e-7, rtol=0)
                test = aged
                ref = published.loc[published.protocol.eq(title) & published.group.eq(group)].iloc[0]
                metric, expected = pooled(test, "selected"), (ref.our_rmse, ref.our_mape)
            else:
                ref = offline.loc[group]
                if not ref.exact_test_labels:
                    raise ValueError(f"Unverified Yohannes archive: {group}")
                hybrid = pd.read_csv(directory / "predictions" / (prefix + "hybrid.csv.gz")).set_index(KEY, verify_integrity=True)
                pd.testing.assert_index_equal(test.index, hybrid.index)
                np.testing.assert_allclose(test.target, hybrid.target, rtol=0, atol=2.5e-7)
                test["selected"] = hybrid.hybrid
                metric, expected = pooled(test, "selected"), (ref.rmse_pp, ref.mape_pct)
            if len(test) != ref.rows:
                raise ValueError(f"Different Yohannes rows: {group} {mode}")
            np.testing.assert_allclose(metric, expected, rtol=0, atol=3e-5)
            display = f"{best} (ширина {widths[best]})" if best in widths else best
            row = dict(record(title, group, ranked, best, pooled(test, best), len(test), "pooled_cycles", display),
                       validation_rows=len(valid))
            yield row
            if mode == "offline":
                yield dict(row, protocol="Yohannes · offline · среднее ошибок")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "selections/article_singles.csv")
    args = parser.parse_args()
    source = args.artifacts.resolve()
    published = pd.read_csv(PROCESSED_RESULTS / "online_neural_blends/comparisons.csv")
    rows = pd.DataFrame([*peng_and_matched(source), *archived_neural(source, published), *yohannes(source, published)])
    if rows.duplicated(["protocol", "group"]).any() or not np.isfinite(rows[["rmse_pp", "mape_pct"]]).all().all():
        raise ValueError("Incomplete single-model results")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    rows.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
