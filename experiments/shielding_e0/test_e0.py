"""Run with .venv/bin/python -m pytest -q experiments/shielding_e0."""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from run_e0 import law, entropy, cases, draw, permute, design, solve, losses, fit, GRID


def test_truth():
    for name, q, p in cases():
        j = law(name, q, p)
        np.testing.assert_allclose(j.sum((0, 1, 2, 3)), [.5, .5])
        base, prop, near = [entropy(j, i) for i in range(3)]
        assert base+1e-12 >= prop and prop+1e-12 >= near
        if name in ('S1', 'S3', 'hidden'):
            assert abs(base-prop) < 1e-12
        if name in ('S1', 'S2', 'visible'):
            assert abs(near-prop) < 1e-12
        if name in ('S3', 'dilute') or (name == 'S2' and p < .6):
            np.testing.assert_allclose(base, .4619662117697654)
            np.testing.assert_allclose(base-near, q*.034216666259923)
        if name == 'dilute':
            assert 0 < base-prop < (base-near)/10
        if name in ('hidden', 'visible'):
            def h(z):
                return -z*np.log(z)-(1-z)*np.log1p(-z)
            np.testing.assert_allclose(base-near, h(.75)-(h(.75+p)+h(.75-p))/2)


def test_permutation():
    for case in ('S2', 'S3'):
        j = law(case, .15, .605 if case == 'S2' else 2/3)
        rng = np.random.default_rng(22)
        raw = draw(j, 600, 2, rng)
        null, shuffled = permute(j, raw, case, rng)
        assert abs(entropy(null, 0)-entropy(null, 2)) < 1e-12
        assert np.any(shuffled != raw)
        assert not np.any(shuffled[:, :, null == 0])
        for axes in ([(5,), (3, 4, 6)] if case == 'S3' else [(4, 5), (3, 6)]):
            np.testing.assert_array_equal(raw.sum(axes), shuffled.sum(axes))


def test_nested_selection_against_sklearn():
    j = law('S3', .15, 2/3)
    mask = j.sum(-1) > 0
    X = design(np.argwhere(mask), 2, True)
    raw = draw(j, 160, 1, np.random.default_rng(7))
    folds = raw[:, :5, mask, :]
    pred, best = fit(X, folds)
    # Expand counts into individual observations and refit using an independent solver.
    flat = np.repeat(np.arange(folds.size), folds.ravel())
    f, i, y = np.unravel_index(flat, folds.shape[1:])
    def train(use, lam):
        clf = LogisticRegression(C=1/lam, solver='lbfgs', tol=1e-11, max_iter=1000)
        return clf.fit(X[i[use], 1:], y[use])
    scores = []
    for lam in GRID:
        ll = 0.
        for k in range(5):
            val = f == k
            clf = train(~val, lam)
            ll -= clf.predict_log_proba(X[i[val], 1:])[np.arange(val.sum()), y[val]].sum()
        scores.append(ll)
    assert best[0] == GRID[np.argmin(scores)]
    ref = train(f >= 0, best[0])
    np.testing.assert_allclose(pred[0], -ref.predict_log_proba(X[:, 1:]), atol=2e-6)
    assert np.isfinite(losses(solve(X, j[mask][None], 0.), X)).all()


def test_posterior_and_core_features():
    j = law('S3', .15, 2/3)
    idx = np.argwhere(j.sum(-1) > 0)
    g, s, r, bit = idx.T
    assert np.all((r >= 1) & (r <= 14))
    prob = expit(np.log(2)*(2*s-5+g*(2*bit-1)))
    pairs = j[j.sum(-1) > 0]
    np.testing.assert_allclose(pairs[:, 1]/pairs.sum(1), prob)
    assert np.array_equal(design(idx, 0, True), design(idx*[1, 1, 0, 0], 0, True))


def test_protocol_sizes():
    for n, holdout in [(160, 40), (600, 150), (5000, 1250)]:
        raw = draw(law('S3', .15, 2/3), n, 2, np.random.default_rng(7))
        counts = raw.sum((2, 3, 4, 5, 6))
        assert (counts[:, :5].sum(1) == n).all()
        assert (counts[:, -1] == holdout).all()
