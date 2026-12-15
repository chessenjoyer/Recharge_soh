from types import SimpleNamespace

import numpy as np
import torch

from benchmarks import peng_charge_articles

from soh.peng.charge_consistency import consistency_loss
from soh.peng.initial_charge import initial_charge


def test_initial_charge_ignores_every_sample_after_the_first_crossing():
    record = dict(relative_time_min=[0., .5, 1., 1.5, 2.], current_A=np.full(5, 4.),
                  voltage_V=np.linspace(3.2, 3.8, 5))
    expected = initial_charge(record)
    assert expected.shape == (24, 3)
    np.testing.assert_allclose(expected[-1, 2], 90.)
    record["voltage_V"][-1] = np.nan
    record["current_A"][-1] = -4.
    np.testing.assert_array_equal(initial_charge(record), expected)
    assert initial_charge({k: v[:3] for k, v in record.items()}) is None


def test_direction_loss_penalizes_disagreement_for_recovery_and_fade():
    previous = torch.tensor([.80, .80, .80])
    observed = torch.tensor([.81, .78, .80])
    assert consistency_loss(observed, previous, observed, previous) == 0
    reverse = 2 * previous - observed
    torch.testing.assert_close(consistency_loss(reverse, previous, observed, previous),
                               (observed - previous).square().mean())


def test_nested_epoch_search_reuses_only_outer_labelled_rows(monkeypatch):
    cells = [SimpleNamespace(cell_id=str(i), rows=np.arange(4)) for i in range(6)]
    monkeypatch.setattr(peng_charge_articles, "targets", lambda cells, nominal: np.tile(np.arange(4), len(cells)))
    monkeypatch.setattr(peng_charge_articles, "training_context",
                        lambda api, labels, seed, context: (np.flatnonzero(labels % 2 == 0), {}))
    best = iter([8, 41, 12])

    def inner_fit(model, source, tune, context, *, seed, epochs, validation, label_indices):
        assert {c.cell_id for c in source}.isdisjoint(c.cell_id for c in tune)
        np.testing.assert_array_equal(np.tile(np.arange(4), len(source))[label_indices],
                                      np.tile([0, 2], len(source)))
        for mask, truth in validation:
            np.testing.assert_array_equal(truth, [0, 2])
            assert mask.sum() == 2
        return None, next(best)

    plan, audit = peng_charge_articles.nested_epochs(cells, {}, None, 2., ["cnn"], inner_fit, 200)
    assert plan == {"cnn": 12}
    assert len(audit) == 3 and all(r["train_rows"] + r["validation_rows"] == 12 for r in audit)
