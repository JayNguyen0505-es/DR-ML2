import numpy as np
import pandas as pd
import pytest
from dr_ml2.evaluate.exams import aggregate_exams
from dr_ml2.stats.cluster import bootstrap, permutation
from dr_ml2.stats.weighted import holm


def frame():
    return pd.DataFrame(
        dict(
            id=["aL", "aR", "bL", "bR", "cL"],
            exam=["a", "a", "b", "b", "c"],
            side=["left", "right", "left", "right", "left"],
            grade=[0, 2, 1, 4, 0],
            score=[0.1, 2.0, 1.0, 3.8, 0.2],
        )
    )


def test_exam_aggregation_max_and_exclude_singleton():
    e = aggregate_exams(frame(), [0.5, 1.5, 2.5, 3.5])
    assert list(e.exam) == ["a", "b"]
    assert list(e.grade) == [2, 4] and list(e.pred) == [2, 4]
    np.testing.assert_array_equal(e.score, [2.0, 3.8])


def test_duplicate_eye_rejected():
    f = frame()
    f.loc[1, "side"] = "left"
    with pytest.raises(ValueError):
        aggregate_exams(f, [0.5, 1.5, 2.5, 3.5])


def test_bootstrap_is_deterministic_and_pairs_share_draws():
    f = frame()
    s = f.score.to_numpy()
    p = np.searchsorted([0.5, 1.5, 2.5, 3.5], s)
    a = bootstrap(f, {"a": (s, p), "b": (s, p)}, draws=32)
    b = bootstrap(f, {"a": (s, p)}, draws=32)
    np.testing.assert_allclose(a["a"], a["b"], equal_nan=True)
    np.testing.assert_allclose(a["a"], b["a"], equal_nan=True)
    assert permutation(f, p, p, draws=25) == (0.0, 1.0)


def test_holm_monotone_and_unsorted():
    r = [{"p": 0.04}, {"p": 0.001}, {"p": 0.02}]
    holm(r)
    assert [x["holm_p"] for x in r] == pytest.approx([0.04, 0.003, 0.04])
