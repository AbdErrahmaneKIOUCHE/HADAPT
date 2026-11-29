import numpy as np
import pytest

from hadapt.evaluation import binary_metrics
from hadapt.model import fit_detector, normalize


def data(seed=0):
    rng = np.random.default_rng(seed)
    benign = rng.normal(10, 1, size=(200, 8))
    attack = rng.normal(14, 1, size=(20, 8))
    return benign, attack


def test_contamination_threshold_is_the_forest_threshold():
    benign, attack = data()
    det = fit_detector(benign, contamination=0.2, seed=1)
    X = np.vstack([benign, attack])
    pred_sklearn = det.forest.predict(X) == -1
    assert np.array_equal(det.predict(X), pred_sklearn | (det.forest.decision_function(X) == 0))
    assert det.info["n_fit_graphs"] == 160 and det.info["n_validation_graphs"] == 40


def test_validation_quantile_threshold():
    benign, attack = data(1)
    det = fit_detector(benign, threshold="validation_quantile", target_fpr=0.1, contamination="auto", seed=0)
    assert det.info["validation_fpr"] == pytest.approx(0.1, abs=0.05)
    m = binary_metrics(np.r_[np.zeros(len(benign)), np.ones(len(attack))], det.predict(np.vstack([benign, attack])),
                       det.score(np.vstack([benign, attack])))
    assert m["auc"] > 0.95 and m["fnr"] == 0


def test_same_seed_same_model():
    benign, attack = data(2)
    a, b = fit_detector(benign, seed=5), fit_detector(benign, seed=5)
    assert np.array_equal(a.score(attack), b.score(attack))


def test_prefixes_and_normalisation():
    benign, _ = data(3)
    prefixes = [benign[i:i + 1] * 0.5 for i in range(len(benign))]
    det = fit_detector(benign, prefixes, normalize_kind="l2", seed=0)
    assert det.info["n_fit_vectors"] == 2 * det.info["n_fit_graphs"]
    np.testing.assert_allclose(np.linalg.norm(normalize(benign, "l2"), axis=1), 1.0)
    np.testing.assert_allclose(normalize(benign, "l1").sum(axis=1), 1.0)
