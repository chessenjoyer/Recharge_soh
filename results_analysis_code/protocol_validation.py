"""Reconstruct validation errors for fixed Liu-archive, Zhao and Yohannes ensemble recipes."""

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from results_analysis_code.article_tables import display_weights
from soh.constants import LIU_CHECKOUT, PROCESSED_RESULTS
from soh.matched_validation import add_neural_validation, oof_score, verify_weights
from soh.metrics import pooled_scores as pooled
from soh.soh_models import pinned_kan
from soh.yohannes.chemistry_data import FOLDERS


def row(protocol, group, valid, ours, author, scope):
    keep = valid.target.notna() & valid.target.gt(0)
    return dict(protocol=protocol, group=group, our_val_rmse=ours[0], our_val_mape=ours[1],
                author_val_rmse=author[0], author_val_mape=author[1], validation_rows=int(keep.sum()),
                validation_cells=valid.loc[keep, "cell"].nunique(), validation_scope=scope)


def archived(artifacts, published):
    cache = {}
    kan = pinned_kan(artifacts / LIU_CHECKOUT)
    for ref in published[published.protocol.str.startswith(("Liu PIKAN (", "Zhao"))].itertuples():
        folder = artifacts / "soh_liu_matched_neural_dec01" / ref.group
        if ref.protocol.startswith("Zhao") or not folder.is_dir():
            folder = artifacts / "soh_pgkan_neural_blends_dec01" / ref.group
        plan = json.loads((folder / "blend.json").read_bytes())
        verify_weights(display_weights(plan), json.loads(ref.weights))
        if folder not in cache:
            cache[folder] = oof_score(artifacts, ref.group, folder, folder.parent.name.startswith("soh_pgkan"), plan, kan)
        valid, ours = cache[folder]
        yield row(ref.protocol, ref.group, valid, ours, (np.nan, np.nan),
                  "ReCharge cross-cell OOF, pooled across validation cycles; author validation uses a different within-development split.")


def yohannes(artifacts, published):
    upstream = artifacts / "article_sources/yohannes_pi_ekan"
    sys.path.insert(0, str(upstream))
    from model.pi_ekan import PIEfficientKAN

    offline = pd.read_csv(PROCESSED_RESULTS / "yohannes_chemistries/matched_offline.csv").set_index("dataset")
    model = PIEfficientKAN([8, 20, 1]).eval()
    allowed = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType]
    for group in FOLDERS:
        for mode, desc in (("online", "online · до заряда"), ("after_charge", "online · после заряда"),
                           ("offline", "offline")):
            matched_hnei = mode == "offline" and group == "NCM_LCO"
            base = artifacts / ("yohannes_hnei_matched" if matched_hnei else "yohannes_chemistry_refit")
            stem = base / "blend_inputs" / f"{group}_{mode}"
            valid = pd.read_csv(str(stem) + "_valid.csv.gz")
            test = pd.read_csv(str(stem) + "_test.csv.gz")
            if (set(valid.cell) & set(test.cell) or valid.duplicated(["cell", "cycle"]).any()
                    or test.duplicated(["cell", "cycle"]).any()):
                raise ValueError(f"Invalid Yohannes battery split: {group} {mode}")

            def infer(part):
                x = torch.from_numpy(np.load(str(stem) + f"_{part}.npy", allow_pickle=False))
                return torch.cat([model(chunk) for chunk in x.split(512)]).numpy().ravel()

            refit = (base / "author" if matched_hnei else artifacts / "yohannes_author_refit") / group / "solution_u.pth"
            model.load_state_dict(torch.load(refit, weights_only=True, map_location="cpu"))
            valid["IAW-PI-EKAN"], test["IAW-PI-EKAN"] = infer("valid"), infer("test")
            title = "Yohannes · " + desc
            if mode != "offline":
                ref = published[published.group.eq(group) & published.protocol.eq(title)].iloc[0]
                folder = artifacts / "soh_yohannes_online_neural_dec01" / group / mode
                plan = json.loads((folder / "blend.json").read_bytes())
                verify_weights(display_weights(plan), json.loads(ref.weights))
                add_neural_validation(valid, folder, plan["widths"])
                weights = plan["weights"]
                archived_test = pd.read_csv(folder / "predictions.csv.gz")
                pd.testing.assert_frame_equal(test[["cell", "cycle", "target"]], archived_test[["cell", "cycle", "target"]])
                check = sum(archived_test[k] * w for k, w in weights.items())
                np.testing.assert_allclose(pooled(test.target, check), [ref.our_rmse, ref.our_mape], atol=3e-5, rtol=0)
                np.testing.assert_allclose(pooled(test.target, test["IAW-PI-EKAN"]), [ref.author_rmse, ref.author_mape], atol=3e-5, rtol=0)
                yield row(title, group, valid, pooled(valid.target, sum(valid[k] * w for k, w in weights.items())),
                          pooled(valid.target, valid["IAW-PI-EKAN"]), "Identical held-out validation cells and cycles, pooled; single author refit.")
                continue
            ref = offline.loc[group]
            weights = {k: v["weight"] for k, v in json.loads(ref.composition).items()}
            check = sum(test[k] * w for k, w in weights.items())
            np.testing.assert_allclose(pooled(test.target, check), [ref.rmse_pp, ref.mape_pct], atol=3e-5, rtol=0)
            ours = pooled(valid.target, sum(valid[k] * w for k, w in weights.items()))
            tag = "Stanford_NCA" if group == "Stanford" else group
            archive = upstream / "Results/SOH_estimation/IAW_PI_EKAN_SOH" / tag
            preds = []
            for run in range(1, 11):
                folder = archive / f"Experiment_{run}"
                lines = (folder / "logs").read_text(encoding="utf-8").splitlines()
                for part, frame in (("VAL    cells", valid), ("TEST   cells", test)):
                    roster, = [ast.literal_eval(line.split(": ", 1)[1]) for line in lines if part in line]
                    if roster != frame.cell.unique().tolist():
                        raise ValueError(f"Unexpected {part} in {group} run {run}")
                with torch.serialization.safe_globals(allowed):
                    saved = torch.load(folder / "model.pth", weights_only=True, map_location="cpu")
                model.load_state_dict(saved["solution_u"])
                np.testing.assert_allclose(test.target, np.load(folder / "true_label.npy").ravel(), atol=2.5e-7, rtol=0)
                np.testing.assert_allclose(infer("test"), np.load(folder / "pred_label.npy").ravel(), atol=3e-6, rtol=0)
                preds.append(infer("valid"))
            method_scores = {"ансамбль": pooled(valid.target, np.mean(preds, axis=0, dtype=float)),
                             "среднее ошибок": np.mean([pooled(valid.target, p) for p in preds], axis=0)}
            for method, authors in method_scores.items():
                yield row(title + " · " + method, group, valid, ours, authors,
                          "Identical held-out validation cells and cycles, pooled; ten archived author checkpoints.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PROCESSED_RESULTS / "selections/protocol_validation.csv")
    args = parser.parse_args()
    root = args.artifacts.resolve()
    published = pd.read_csv(PROCESSED_RESULTS / "online_neural_blends/comparisons.csv")
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        network = list(archived(root, published))
    with torch.inference_mode():
        rows = pd.DataFrame([*network, *yohannes(root, published)])
    if rows.duplicated(["protocol", "group"]).any() or len(rows) != 47:
        raise ValueError("Incomplete article validation")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    rows.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
