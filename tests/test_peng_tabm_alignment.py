import pandas as pd
import pytest

from benchmarks.peng_tabm import KEY, matched


def test_tabm_join_rejects_misaligned_forecasts():
    old = pd.DataFrame({"cell": ["A", "B"], "original_row": [0, 0],
                        "target": [1.0, 0.95], "ridge": [0.97, 0.94]})
    new = old.drop(columns="ridge").assign(tabm=[0.96, 0.92])
    assert list(matched(old, new, KEY).columns) == ["target", "ridge", "tabm"]
    for invalid in (new.iloc[::-1], new.iloc[:1], pd.concat([new, new.iloc[:1]])):
        with pytest.raises(ValueError, match="keys"):
            matched(old, invalid, KEY)
    with pytest.raises(AssertionError):
        matched(old, new.assign(target=1.0), KEY)
