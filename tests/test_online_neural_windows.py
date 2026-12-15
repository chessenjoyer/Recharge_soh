import numpy as np
import pytest
import torch

from soh.sequence_models import SequenceRegressor, closest_width, parameter_count, trailing_windows


def test_window_uses_only_same_cell_prefix():
    ids = np.repeat(["a", "b"], [12, 4])
    values = np.arange(len(ids))[:, None]
    windows = trailing_windows(values, ids)[:, :, 0]
    np.testing.assert_array_equal(windows[11], np.arange(2, 12))
    assert (windows[12] == 12).all()
    for t, indices in enumerate(windows):
        assert np.all(indices <= t) and np.all(ids[indices] == ids[t])
        prefix = trailing_windows(values[:t+1], ids[:t+1])
        np.testing.assert_array_equal(prefix[-1, :, 0], indices)


@pytest.mark.parametrize("features", [8, 17])
@pytest.mark.parametrize("family", ["lstm", "gru", "transformer"])
def test_sequence_parameter_budget_matches_trainable_weights(family, features):
    width = closest_width(family, 40_000, features)
    model = SequenceRegressor(family, features, width)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert count == parameter_count(family, width, features)
    with torch.inference_mode():
        assert model(torch.zeros(2, 10, features)).shape == (2,)


def test_width_search_keeps_best_validation_score_when_plateau_stops(tmp_path, monkeypatch):
    from soh import sequence_models as models

    cells = np.array(["a", "b"])
    target = np.ones(2)
    windows = np.zeros((2, models.WINDOW, 3))
    fold = models.WindowFold(windows, target, cells, np.zeros(2), np.arange(2), windows)
    errors = iter([.2, .1, .099, .11])
    monkeypatch.setattr(models, "FAMILIES", ("gru",))
    monkeypatch.setattr(models, "fit_window_model", lambda *args: target + next(errors))

    result = models.search_widths([(np.ones(2, dtype=bool), fold)], cells, target, None,
                                  output_dir=tmp_path, device="cpu")
    # The third width beats the second by 1%. It wins even though the plateau counter advances.
    width = models.closest_width("gru", 4 * models.START, 3)
    assert result["widths"] == {"gru": width}
    assert result["weights"] == {"gru": 1.0}
    np.testing.assert_array_equal(np.load(tmp_path / f"gru_{width}_oof.npy"), target + .099)
