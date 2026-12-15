import pytest

from benchmarks.full_run import select_stages


def test_author_alias_resumes_at_first_recorded_device():
    jobs = dict.fromkeys(["prepare", "liu_cuda", "liu_cpu", "score"])
    assert select_stages(jobs, steps=["liu"]) == ["liu_cuda", "liu_cpu"]
    assert select_stages(jobs, start_at="liu") == ["liu_cuda", "liu_cpu", "score"]
    with pytest.raises(ValueError, match="more than once"):
        select_stages(jobs, steps=["liu", "liu_cpu"])
    with pytest.raises(ValueError, match="Unknown stage"):
        select_stages(jobs, start_at="wang")
