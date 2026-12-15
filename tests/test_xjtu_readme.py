import csv
from pathlib import Path
from shutil import copyfile

import pytest

from soh.release.xjtu_readme import heldout_rows, update_xjtu_readmes


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = Path("experiments/xjtu_capacity")


@pytest.fixture
def release(tmp_path):
    for path in [Path("README.md"), EXPERIMENT / "README.md",
                 EXPERIMENT / "results/selection.json", EXPERIMENT / "results/heldout_comparison.csv",
                 EXPERIMENT / "results/heldout_by_seed.csv", Path("experiments/xjtu_pooled/results/plan.json"),
                 Path("experiments/xjtu_pooled_physics/results/comparison.csv"),
                 Path("experiments/xjtu_wang_loss_ablation/results/summary.csv"),
                 Path("experiments/xjtu_unseen_regime/results/matched_control_mode.csv"),
                 Path("experiments/xjtu_partial_charge/results/metrics.csv"),
                 Path("experiments/xjtu_partial_charge/results/coverage.csv"),
                 Path("processed_results/peng_online_selection/comparison.csv")]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / path, tmp_path / path)
    return tmp_path


@pytest.mark.parametrize(("path", "number"), [
    ("README.md", "0,7842"), ("README.md", "0,7542"),
    ("README.md", "0,8341"), ("README.md", "0,8668"),
    ("README.md", "1,7370"), ("README.md", "1,6295"), ("README.md", "5,1111"),
    (EXPERIMENT / "README.md", "0,6902"), (EXPERIMENT / "README.md", "0,6310"),
])
def test_published_xjtu_result_must_match_source(release, path, number):
    update_xjtu_readmes(release, check=True)
    path = release / path
    valid = path.read_text(encoding="utf-8")
    assert number in valid
    path.write_text(valid.replace(number, "9,9999", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the released metrics"):
        update_xjtu_readmes(release, check=True)
    update_xjtu_readmes(release, check=False)
    assert path.read_text(encoding="utf-8") == valid


@pytest.mark.parametrize("error", ["NaN", "missing", "duplicate", "wrong_median"])
def test_invalid_heldout_data_cannot_be_published(release, error):
    path = release / EXPERIMENT / "results/heldout_comparison.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if error == "missing":
        rows.pop()
    elif error == "duplicate":
        rows[1] = rows[0]
    else:
        rows[0]["selected_rmse_pp"] = "9.9999" if error == "wrong_median" else error
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        heldout_rows(release)
