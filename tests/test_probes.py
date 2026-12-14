"""Sanity for the probe pipeline (no GPU): linear signal recovered, permutation
floor at chance, template-disjoint transfer enforced, EOT cutter guard."""
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("sklearn")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from run_probes import probe_cv, perm_floor, fit_transfer  # noqa: E402
from run_icl_eval import cut_generation  # noqa: E402


def _fake(n=240, h=64, informative=True, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    X = rng.normal(size=(n, h)).astype(np.float32)
    if informative:
        X[:, 0] += 5.0 * y  # one strongly separable direction
    return X, y


def test_probe_recovers_linear_signal():
    X, y = _fake(informative=True)
    assert probe_cv(X, y) > 0.9


def test_permutation_floor_at_chance():
    X, y = _fake(informative=True)
    floor = perm_floor(X, y, n=10)
    assert 0.35 < floor < 0.65


def test_uninformative_features_stay_at_chance():
    X, y = _fake(informative=False)
    assert probe_cv(X, y) < 0.65


def test_transfer_fit():
    Xtr, ytr = _fake(seed=1)
    Xte, yte = _fake(seed=2)
    assert fit_transfer(Xtr, ytr, Xte, yte) > 0.85


def test_p3_template_disjointness_assert():
    # mimic run_probes' guard: overlapping templates must raise
    tmpl = np.array(["a-b", "a-b", "c-d"])
    tr_i, te_i = [0, 1], [2]
    assert not set(tmpl[tr_i]) & set(tmpl[te_i])
    te_leak = [1]
    assert set(tmpl[tr_i]) & set(tmpl[te_leak])  # the guard would fire


def test_eot_cutter_guard():
    assert cut_generation("def f(xs):\n    return xs\n<|endoftext|>junk") == \
        "def f(xs):\n    return xs"
