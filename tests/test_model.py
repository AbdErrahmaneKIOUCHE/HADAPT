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
    det = fit_detector(benign, contamination=0.2, threshold="contamination", validation_fraction=0.2,
                       normalize_kind="none", seed=1)
    X = np.vstack([benign, attack])
    pred_sklearn = det.forest.predict(X) == -1
    assert np.array_equal(det.predict(X), pred_sklearn | (det.forest.decision_function(X) == 0))
    assert det.info["n_fit_graphs"] == 160 and det.info["n_validation_graphs"] == 40


def test_validation_quantile_threshold():
    benign, attack = data(1)
    det = fit_detector(benign, threshold="validation_quantile", target_fpr=0.1, validation_fraction=0.2,
                       normalize_kind="none", seed=0)
    assert det.info["validation_fpr"] == pytest.approx(0.1, abs=0.05)
    m = binary_metrics(np.r_[np.zeros(len(benign)), np.ones(len(attack))], det.predict(np.vstack([benign, attack])),
                       det.score(np.vstack([benign, attack])))
    assert m["auc"] > 0.95 and m["fnr"] == 0


def test_same_seed_same_model():
    benign, attack = data(2)
    a, b = fit_detector(benign, seed=5), fit_detector(benign, seed=5)
    assert a.threshold == b.threshold
    assert np.array_equal(a.score(attack), b.score(attack))


def test_prefixes_and_normalisation():
    benign, _ = data(3)
    prefixes = [benign[i:i + 1] * 0.5 for i in range(len(benign))]
    det = fit_detector(benign, prefixes, normalize_kind="l2", threshold="contamination", seed=0)
    assert det.info["n_fit_vectors"] == 2 * det.info["n_fit_graphs"]
    np.testing.assert_allclose(np.linalg.norm(normalize(benign, "l2"), axis=1), 1.0)
    np.testing.assert_allclose(normalize(benign, "l1").sum(axis=1), 1.0)


def test_cantelli_threshold_on_out_of_fold_scores():
    rng = np.random.default_rng(4)
    benign = rng.poisson(5, size=(150, 30)).astype(float)
    attack = rng.poisson(5, size=(30, 30)).astype(float)
    attack[:, 15:] = 0  # half of the usual substrings never occur...
    attack[:, :3] += 40  # ...and a few others are over-represented
    det = fit_detector(benign, seed=0)  # log normalisation + Cantelli threshold
    assert det.info["threshold_mode"] == "cantelli" and det.info["n_fit_graphs"] == 150
    assert det.info["oof_fpr"] <= 0.1  # Cantelli bound
    fresh = rng.poisson(5, size=(200, 30)).astype(float)
    assert det.predict(fresh).mean() <= 0.1 and det.predict(attack).all()
    # log + L2: a graph and the same graph twice as long are identical up to the log damping
    np.testing.assert_allclose(np.linalg.norm(normalize(benign, "log"), axis=1), 1.0)
