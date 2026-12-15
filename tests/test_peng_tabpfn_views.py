import numpy as np
import pytest

from benchmarks.peng_tabpfn_views import predict_fixed_batches


@pytest.mark.parametrize("offset_by_other_queries", [False, True])
def test_fixed_shape_and_detection_of_query_dependencies(offset_by_other_queries):
    filler = np.zeros((4, 1))
    x = np.arange(1, 8, dtype=float)[:, None]

    class Estimator:
        def predict(self, batch):
            assert batch.shape == filler.shape
            offset = batch.sum() if offset_by_other_queries else 0
            return batch[:, 0] + offset

    result, delta = predict_fixed_batches(Estimator(), x, filler, audit=True)
    assert result.shape == (7,)
    if offset_by_other_queries:
        assert delta > 0
    else:
        np.testing.assert_array_equal(result, x[:, 0])
        assert delta == 0
