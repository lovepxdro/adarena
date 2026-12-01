"""Testa o protocolo de split e de calibração E6-P, sem carregar Parquet real."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'docs' / 'scientific' / 'scripts'))
from e6_preflight import deduplicate, make_splits, split_benign_validation, sha_ids


def test_dedup_by_features_and_label():
    x = np.array([[1., 2.], [1., 2.], [1., 2.], [3., 4.]])
    y = np.array([0, 0, 1, 0])
    np.testing.assert_array_equal(deduplicate(x, y), [0, 2, 3])


def test_splits_disjoint_and_reproducible():
    y = np.array([0] * 500 + [1] * 500)
    a = make_splits(y, seed=20, test_size=.2, val_size=.1)
    b = make_splits(y, seed=20, test_size=.2, val_size=.1)
    assert list(map(len, a)) == [700, 100, 200]
    for v, w in zip(a, b):
        assert np.array_equal(v, w)
    assert not len(set(a[0]) & set(a[1]))
    assert not len(set(a[0]) & set(a[2]))
    assert not len(set(a[1]) & set(a[2]))


def test_calibration_is_independent_and_seed_stable():
    y = np.array([0] * 1500 + [1] * 1500)
    _, val, test = make_splits(y, seed=42, test_size=.2, val_size=.1)
    early, calib = split_benign_validation(val, y, 42)
    assert not len(set(early) & set(calib))
    assert not len(set(calib) & set(test))
    assert not len(set(early) & set(test))
    assert len(early) + len(calib) == int((y[val] == 0).sum())
    assert sha_ids(calib) == sha_ids(split_benign_validation(val, y, 42)[1])


def test_small_calibration_rejected():
    y = np.zeros(30)
    with pytest.raises(ValueError):
        split_benign_validation(np.arange(30), y, 1)
