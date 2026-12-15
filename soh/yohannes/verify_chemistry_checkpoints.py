"""Replay the upstream solution network on each current test set and audit the archive."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from soh.constants import ARTIFACTS, PROCESSED_RESULTS, REPLAY_YOHANNES_COMMIT, YOHANNES_CHECKOUT
from soh.cycle_data import verify_commit
from soh.yohannes.chemistry_data import FOLDERS
from soh.yohannes.chemistry_models import scores


def run(author, out, artifacts):
    sys.path.insert(0, str(author.resolve()))
    from dataloader import dataloader as loader
    from model.pi_ekan import PIEfficientKAN

    model = PIEfficientKAN([8, 20, 1]).eval()
    audit = []
    artifacts.mkdir(parents=True, exist_ok=True)
    safe_types = [np._core.multiarray.scalar, np.dtype, np.dtypes.Float32DType, np.dtypes.Float64DType]
    for group, folder in FOLDERS.items():
        directory = author / "DataSet" / folder / "PS-BO Window Selected"
        config = loader.get_dataset_config(group, dataset_dir=directory)
        with redirect_stdout(StringIO()):
            data = loader.load_dataset(SimpleNamespace(batch_size=256, normalization_method="min-max"), config)
        xt, _, yt, _ = data["test"].dataset.tensors
        y = yt.numpy().ravel()
        tag = "Stanford_NCA" if group == "Stanford" else group
        root = author / "Results/SOH_estimation/IAW_PI_EKAN_SOH" / tag
        predictions = []
        for seed in range(1, 11):
            exp = root / f"Experiment_{seed}"
            with torch.serialization.safe_globals(safe_types):
                state = torch.load(exp / "model.pth", map_location="cpu", weights_only=True)
            model.load_state_dict(state["solution_u"])
            with torch.inference_mode():
                p = torch.cat([model(chunk) for chunk in xt.split(512)]).numpy().ravel()
            predictions.append(p)
            archived_y = np.load(exp / "true_label.npy", allow_pickle=False).ravel()
            rows_match = np.array_equal(archived_y, y)
            err = np.nan
            if rows_match:
                archive = np.load(exp / "pred_label.npy", allow_pickle=False).ravel()
                err = np.max(np.abs(archive - p))
            audit.append(dict(dataset=group, run=str(seed), rows=len(y), archive_rows=len(archived_y),
                              labels_identical=rows_match, max_abs_prediction_diff=err, **scores(y, p)))
        average = np.mean(predictions, axis=0, dtype=np.float64)
        pd.DataFrame(dict(cell=data["sample_cells"]["test"], cycle=data["sample_cycle_indices"]["test"],
                          target=y, prediction=average)).to_csv(
                              artifacts / f"{group}_checkpoint_predictions.csv.gz", index=False)
        audit.append(dict(dataset=group, run="uniform_10_predictions", rows=len(y),
                          archive_rows=len(archived_y), labels_identical=rows_match, max_abs_prediction_diff=np.nan,
                          **scores(y, average)))
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit).to_csv(out, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, default=YOHANNES_CHECKOUT)
    parser.add_argument("--out", type=Path, default=PROCESSED_RESULTS / "yohannes_chemistries/checkpoints.csv")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS / "yohannes_chemistry_refit/predictions")
    args = parser.parse_args()
    verify_commit(args.author, REPLAY_YOHANNES_COMMIT)
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.author, args.out, args.artifacts)
