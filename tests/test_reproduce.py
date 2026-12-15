import pandas as pd
import pytest

from benchmarks.reproduce import reproduce, verify_outputs


def test_reproduction_rejects_changed_scores_and_leaves_existing_files(tmp_path):
    source, result = tmp_path / "source", tmp_path / "result"
    source.mkdir()
    result.mkdir()
    pd.DataFrame({"rmse_pp": [0.8]}).to_csv(source / "scores.csv", index=False)
    original = "rmse_pp\n0.85\n"
    (result / "scores.csv").write_text(original)

    with pytest.raises(AssertionError, match="scores.csv"):
        verify_outputs(result, source, ["scores.csv"])
    with pytest.raises(ValueError, match="empty directory"):
        reproduce(result)
    assert (result / "scores.csv").read_text() == original
