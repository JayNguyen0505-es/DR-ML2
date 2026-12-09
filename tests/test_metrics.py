import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from dr_ml2.evaluate.metrics import qwk, describe_predictions
from dr_ml2.calibrate.itune import decode, fit_decoder
from dr_ml2.stats import weighted


def test_qwk_matches_sklearn_with_missing_grades():
    y = np.array([0, 0, 0, 2, 2, 4, 4])
    p = np.array([0, 1, 2, 2, 3, 3, 4])
    expected = cohen_kappa_score(y, p, labels=range(5), weights="quadratic")
    assert qwk(y, p) == pytest.approx(expected)
    assert weighted.qwk(np.ones((1, len(y))), y, p)[0] == pytest.approx(expected)


def test_cutoff_equality_is_upper_grade():
    s = np.array([-0.1, 0.5, 1.5, 2.5, 3.5, 5.0])
    _, p = decode(s, dict(kind="bootstrap_nm", cutoffs=[0.5, 1.5, 2.5, 3.5]))
    np.testing.assert_array_equal(p, [0, 1, 2, 3, 4, 4])


def test_tied_auc_and_single_class_undefined():
    y = np.array([0, 1, 2, 3])
    s = np.array([0.5, 0.5, 1.0, 1.0])
    p = np.array([0, 0, 2, 2])
    values = weighted.evaluate(np.ones((1, 4)), y, s, p)
    assert values[0, 4] == pytest.approx(roc_auc_score(y >= 1, s))
    assert describe_predictions([1, 2], [1.0, 2.0], [1, 2])["any_auc"] is None


def test_calibration_uses_supplied_sources():
    f = pd.DataFrame(
        {"source": ["APTOS"] * 5 + ["EyePACS"] * 5 + ["FGADR"] * 5, "grade": list(range(5)) * 3}
    )
    scores = f.grade.to_numpy(float)
    d = fit_decoder(f, scores, "pooled_nm")
    assert np.all(np.diff(d["cutoffs"]) > 0)
    assert qwk(f.grade, decode(scores, d)[1]) == pytest.approx(1.0)
