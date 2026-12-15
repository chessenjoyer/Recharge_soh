import csv
import subprocess
import sys

import pandas as pd
import pytest

from benchmarks.full_run import execute
from benchmarks.stages import commands
from soh.constants import PROCESSED_RESULTS, PROJECT_ROOT, SUPERVISOR_REPORT_NAME


def report_jobs(tmp_path):
    return commands(tmp_path / "workspace", tmp_path, "cpu", tmp_path / "pgkan", include_author_training=False)


def test_missing_reference_stops_before_training(tmp_path, monkeypatch):
    jobs = report_jobs(tmp_path)
    calls = []

    def reject(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", reject)
    with pytest.raises(subprocess.CalledProcessError):
        execute(jobs, ["peng", "supervisor"], tmp_path)
    assert calls == [[sys.executable, "-m", *map(str, jobs["supervisor"]), "--check-inputs"]]


def test_fresh_run_report_keeps_published_xjtu_and_identifies_new_scores(tmp_path):
    docx = pytest.importorskip("docx")
    results = tmp_path / "published/online_neural_blends/comparisons.csv"
    results.parent.mkdir(parents=True)
    fresh = pd.read_csv(PROCESSED_RESULTS / "online_neural_blends/comparisons.csv")
    fresh.loc[fresh.protocol == "Peng · online", ["our_rmse", "our_mape"]] = [2.3456, 3.4567]
    fresh.to_csv(results, index=False)
    jobs = report_jobs(tmp_path)
    execute(jobs, ["supervisor"], tmp_path)
    report = docx.Document(tmp_path / SUPERVISOR_REPORT_NAME)
    heldout, current = report.tables[-2:]
    with (PROJECT_ROOT / "experiments/xjtu_capacity/results/heldout_comparison.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for source, row in zip(rows, heldout.rows[1:-1], strict=True):
        label = " / ".join(f"{float(source[key]):.4f}".replace(".", ",") for key in ["selected_rmse_pp", "selected_mape_pct"])
        assert [row.cells[n].text for n in (0, 4)] == [source["group"].removeprefix("XJTU-"), label]
    assert [cell.text for cell in heldout.rows[-1].cells[1:3]] == ["13", "5 587"]
    assert next(row.cells[3].text for row in current.rows if row.cells[0].text == "Peng · online") == "2,3456 / 3,4567"
    assert "Приложение 11" in " ".join(p.text for p in report.paragraphs)
