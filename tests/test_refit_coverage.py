import json

import pandas as pd
import pytest

from soh.constants import PROCESSED_RESULTS
from soh.release.refit import verify_results


def test_refit_verification_requires_every_planned_group(tmp_path):
    plan = {"benchmark": "liu", "liu_groups": ["XJTU_B1", "XJTU_B2"]}
    (tmp_path / "run.json").write_text(json.dumps(plan))
    with pytest.raises(FileNotFoundError):
        verify_results(tmp_path)
    first = pd.read_csv(PROCESSED_RESULTS / "full_refit/liu.csv").query("label == 'XJTU_B1'")
    first.to_csv(tmp_path / "liu.csv", index=False)
    with pytest.raises(AssertionError):
        verify_results(tmp_path)
    plan["liu_groups"] = ["XJTU_B1"]
    (tmp_path / "run.json").write_text(json.dumps(plan))
    verify_results(tmp_path)
