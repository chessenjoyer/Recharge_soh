import numpy as np
import pandas as pd
import pytest

from benchmarks.report_author_refits import paired_scores
from benchmarks.compare_online_authors import peng_cell_paths


def test_tju_cell_identity_includes_chemistry_folder():
    a = "TJU data/Dataset_1_NCA_battery"
    b = "TJU data/Dataset_2_NCM_battery"
    paths = [f"{a}/CY25-05_1-#2.csv", f"{b}/CY25-05_1-#2.csv", f"{a}/reference.csv"]
    selection = {"test_cells": ["CY25-05_1-#2"], "folds": [{"valid": ["reference"], "source": []}]}
    resolved, development = peng_cell_paths(selection, paths, "Dataset_1_NCA_battery")
    assert resolved["CY25-05_1-#2"] == paths[0]
    assert paths[1] not in set(resolved.values()) | development
    with pytest.raises(ValueError, match="Ambiguous"):
        peng_cell_paths(selection, paths)


@pytest.mark.parametrize("mismatch", [None, "cycle", "target", "development"])
def test_author_comparison_requires_matching_cells_cycles_and_labels(mismatch):
    reference = pd.DataFrame({"label": ["MIT"] * 3, "cell": ["a", "b", "b"], "cycle": [0, 0, 1],
                              "target": [1.0, 0.5, 0.5], "recharge": [1.0, 0.5, 0.5]})
    observed = reference[["cell", "cycle", "target"]].assign(prediction=[0.9, 0.5, 0.5]).iloc[::-1].copy()
    run = {"author": "pgkan", "group": "MIT", "seed": 42, "development_cells": ["d"], "test_cells": ["a", "b"]}
    folds = {"MIT": {"validation_folds": {"d": 1}, "test_cells": ["a", "b"]}}
    if mismatch == "cycle":
        observed.loc[0, "cycle"] = 2
    if mismatch == "target":
        observed.loc[0, "target"] = 0.99
    if mismatch == "development":
        run["development_cells"] = ["x"]
    score = paired_scores(observed, run, reference, folds)
    assert score["paired"] == (mismatch is None)
    if mismatch:
        assert "author_rmse_pp" not in score
    else:
        np.testing.assert_allclose([score["author_rmse_pp"], score["author_mape_pct"]], [5.0, 5.0])
        assert score["recharge_rmse_pp"] == score["recharge_mape_pct"] == 0.0
