"""Train every model in the release and score the pinned article test splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.constants import (
    BENCHMARK_PROTOCOLS,
    BENCHMARK_THREADS,
    BENCHMARK_TOLERANCE,
    NCMNetworkConfig,
    PROCESSED_RESULTS,
    PROJECT_ROOT,
    REFIT_PROTOCOL,
    REPLAY_YOHANNES_COMMIT,
    TABLE71_BLENDS_NAMES,
    YOHANNES_CHECKOUT,
)
from soh.release import refit_liu
from soh.release.evaluation import sha256, verify_commit
from soh.yohannes import xjtu_ncm_regimes, xjtu_physics_matched, xjtu_piekan_article_audit
from soh.yohannes.xjtu_piekan_matched_benchmark import inputs, metric


def refit_transformers(data, prepared, names, config, device, output):
    splits = xjtu_physics_matched.tensors(data, device, config.window)
    predictors, hashes, training = {}, {}, []
    output.mkdir()
    for name in names:
        family, separator, seed = name.partition(" seed ")
        if family != "Transformer" or not separator:
            raise ValueError(f"Unknown released Transformer recipe: {name}")
        model, state, stats = xjtu_physics_matched.train(config, int(seed), splits, {}, device)
        path = output / f"Transformer_{seed}.pth"
        torch.save(state, path)
        hashes[name] = sha256(path)
        # The published ensemble computed predictions on CPU from the fitted weights.
        model.cpu()

        def predict(part, model=model):
            return xjtu_physics_matched.infer(model, prepared[part][0]).numpy().ravel().astype(float)

        predictors[name] = predict
        training.append(dict(model=name, seed=int(seed), best_epoch=stats["best_epoch"],
                             epochs_ran=stats["epochs_ran"], validation_rmse=stats["validation_rmse"]))
        print(f"{name}: refitted, best epoch {stats['best_epoch']}", flush=True)
    return predictors, hashes, training


def refit_yohannes(artifacts, output, protocol, device):
    author = artifacts / YOHANNES_CHECKOUT
    verify_commit(author, REPLAY_YOHANNES_COMMIT)
    config = NCMNetworkConfig(**protocol["configs"]["Transformer"])
    training_log, fitted = [], {}

    def fit_models(data, prepared, names):
        predictors, hashes, training = refit_transformers(
            data, prepared, names, config, device, output / "yohannes_weights",
        )
        training_log.extend(training)
        fitted.update(predictors)
        return predictors, hashes

    reference = PROCESSED_RESULTS / "pi_ekan/ncm_compact_selection.json"
    xjtu_ncm_regimes.run(None, None, reference, output / "yohannes_recharge", author=author, refit=fit_models)
    _, _, _, _, meta = inputs(author=author)
    for row in training_log:
        p = fitted[row["model"]]("test")
        row.update(metric(meta["test"].assign(prediction=p)))
    pd.DataFrame(training_log).to_csv(output / "yohannes_members.csv", index=False)
    xjtu_piekan_article_audit.run(author=author, output=output / "yohannes_author")


def print_results(output):
    for filename, columns in (
        ("liu.csv", ["label", "recharge_rmse", "recharge_mape", "paper_rmse", "paper_mape"]),
        ("yohannes_recharge/comparison.csv", ["model", "regime", "rmse", "mape"]),
    ):
        path = output / filename
        if path.is_file():
            print(pd.read_csv(path)[columns].round(6).to_string(index=False))


def verify_results(output):
    run = json.loads((output / "run.json").read_bytes())
    if run["benchmark"] not in BENCHMARK_PROTOCOLS:
        raise ValueError("Unknown refit benchmark")
    for name, generated, published, index, fields in (
        ("liu", "liu.csv", "full_refit/liu.csv", ["label"], ["recharge_rmse", "recharge_mape"]),
        ("yohannes", "yohannes_recharge/comparison.csv", "full_refit/yohannes.csv", ["model", "regime"], ["rmse", "mape"]),
    ):
        if run["benchmark"] not in (name, "both"):
            continue
        actual = pd.read_csv(output / generated).set_index(index, verify_integrity=True).sort_index()
        expected = pd.read_csv(PROCESSED_RESULTS / published).set_index(index, verify_integrity=True)
        if name == "liu":
            expected = expected.loc[run["liu_groups"]]
        expected = expected.sort_index()
        pd.testing.assert_index_equal(actual.index, expected.index)
        counts = ["test_batteries", "matched_cycles", "scored_cycles"] if name == "liu" else ["test_cells", "test_rows"]
        pd.testing.assert_frame_equal(actual[counts], expected[counts], check_dtype=False)
        np.testing.assert_allclose(actual[fields], expected[fields],
                                   atol=BENCHMARK_TOLERANCE, rtol=0, err_msg=generated)
    print(f"Refit metrics match the recorded GPU run within {BENCHMARK_TOLERANCE:g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=PROJECT_ROOT, help="Directory containing artifacts/")
    parser.add_argument("--output", type=Path, required=True, help="New directory for model outputs and scores")
    parser.add_argument("--benchmark", choices=BENCHMARK_PROTOCOLS, default="both")
    parser.add_argument("--liu-groups", nargs="+", choices=TABLE71_BLENDS_NAMES,
                        help="Refit only these Liu rows (default: all eleven cohorts)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--verify-refit", action="store_true", help="Require the recorded refit metrics within 1e-6")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use a CUDA-enabled PyTorch or pass --device cpu.")
    if args.liu_groups and args.benchmark == "yohannes":
        parser.error("--liu-groups applies only to the Liu benchmark")
    protocol = json.loads(REFIT_PROTOCOL.read_bytes())
    artifacts = args.workspace.resolve() / "artifacts"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "run.json").write_text(json.dumps(dict(
        protocol_sha256=sha256(REFIT_PROTOCOL), benchmark=args.benchmark, device=args.device,
        liu_groups=args.liu_groups or list(TABLE71_BLENDS_NAMES), torch_version=torch.__version__,
    ), indent=2) + "\n", encoding="utf-8")
    torch.set_num_threads(BENCHMARK_THREADS)
    with threadpool_limits(limits=BENCHMARK_THREADS):
        if args.benchmark in ("both", "liu"):
            groups = tuple(dict.fromkeys(args.liu_groups or TABLE71_BLENDS_NAMES))
            refit_liu.run(artifacts, output, protocol["liu"], groups, torch.device(args.device))
        if args.benchmark in ("both", "yohannes"):
            refit_yohannes(artifacts, output, protocol["yohannes"], torch.device(args.device))
    print_results(output)
    if args.verify_refit:
        verify_results(output)
