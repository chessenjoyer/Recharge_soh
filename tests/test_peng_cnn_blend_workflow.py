"""Exercise stage boundaries without retraining the expensive CNN models."""

import json
from types import SimpleNamespace

import pytest

from benchmarks import peng_cnn_blend


def test_all_freezes_selection_before_test_training(tmp_path, monkeypatch):
    events = []
    output = tmp_path / "result"
    monkeypatch.setattr(peng_cnn_blend, "CurrentEnsemble", lambda: object())
    monkeypatch.setattr(peng_cnn_blend, "author_api", lambda path: SimpleNamespace(
        data=SimpleNamespace(FIT_UNITS=[("group", None, None)])))
    monkeypatch.setattr(peng_cnn_blend, "train_cnn", lambda a, f, o, d, s: events.append(s))

    def select(artifacts, forecasts, out, baseline):
        events.append("select")
        (out / "plans.json").write_text(json.dumps({"group": {"selected": {}, "without_cnn": {}}}))

    monkeypatch.setattr(peng_cnn_blend, "select_all", select)
    monkeypatch.setattr(peng_cnn_blend, "score_all", lambda *args: events.append("score"))
    peng_cnn_blend.main(["--artifacts", str(tmp_path), "--output", str(output), "--train-cnn"])
    assert events == ["validation", "select", "test", "score"]


def test_incomplete_plan_cannot_start_test_training(tmp_path, monkeypatch):
    events = []
    (tmp_path / "plans.json").write_text(json.dumps({"group": {"selected": {}}}))
    monkeypatch.setattr(peng_cnn_blend, "CurrentEnsemble", lambda: object())
    monkeypatch.setattr(peng_cnn_blend, "author_api", lambda path: SimpleNamespace(
        data=SimpleNamespace(FIT_UNITS=[("group", None, None)])))
    monkeypatch.setattr(peng_cnn_blend, "train_cnn", lambda *args: events.append("train"))
    monkeypatch.setattr(peng_cnn_blend, "score_all", lambda *args: events.append("score"))
    with pytest.raises(ValueError, match="every Peng group"):
        peng_cnn_blend.main(["--artifacts", str(tmp_path), "--output", str(tmp_path),
                             "--stage", "score", "--train-cnn"])
    assert not events


def test_cli_defaults_and_legacy_imports():
    from soh.peng.cnn_forecasts import CNN, add_cnn
    from soh.peng.cnn_selection import METRICS, choose

    args = peng_cnn_blend.parse_args(["--artifacts", "data"])
    assert args.stage == "all" and args.device == "auto" and not args.train_cnn
    assert args.output is None and args.forecasts is None
    assert peng_cnn_blend.CNN is CNN and peng_cnn_blend.add_cnn is add_cnn
    assert peng_cnn_blend.METRICS is METRICS and peng_cnn_blend.choose is choose
