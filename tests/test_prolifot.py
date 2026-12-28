"""Tests against analytical cases."""
import numpy as np
import pytest

import prolifot as po

rng = np.random.default_rng(0)


# --- Wasserstein-Fisher-Rao -------------------------------------------------

def test_wfr_pure_growth_is_hellinger():
    # same point, masses 1 and 4: WFR^2 = 4 delta^2 (1 - 2)^2
    d = po.wfr_distance([[0.0]], [[0.0]], [1.0], [4.0], delta=0.7, eps=1e-4)
    assert d == pytest.approx(2 * 0.7, rel=1e-2)


def test_wfr_two_diracs_closed_form():
    delta, dist = 1.0, 1.2
    expected = np.sqrt(8 * delta**2 * (1 - np.cos(dist / (2 * delta))))
    d = po.wfr_distance([[0.0]], [[dist]], [1.0], [1.0], delta=delta, eps=1e-4)
    assert d == pytest.approx(expected, rel=1e-2)


def test_wfr_far_apart_is_destroy_and_create():
    # beyond pi*delta nothing moves: mass 1 destroyed, mass 1 created
    d = po.wfr_distance([[0.0]], [[10.0]], [1.0], [1.0], delta=1.0, eps=1e-4)
    assert d == pytest.approx(np.sqrt(8.0), rel=1e-2)


def test_wfr_tends_to_w2_for_large_delta():
    x, y = rng.normal(size=(15, 2)), rng.normal(size=(15, 2)) + 0.3
    import atheneiot as aot
    w2 = np.sqrt(aot.emd2(aot.uniform(15), aot.uniform(15), aot.sqeuclidean(x, y)))
    assert po.wfr_distance(x, y, delta=30.0, eps=1e-3) == pytest.approx(w2, rel=5e-2)


# --- Schrodinger bridge -----------------------------------------------------

def test_bridge_endpoints_and_marginals():
    x0, x1 = rng.normal(size=(60, 2)), rng.normal(size=(60, 2)) + [3.0, 0.0]
    sb = po.SchrodingerBridge(x0, x1, sigma=0.3).fit()
    assert np.allclose(sb.plan.sum(1), 1 / 60, atol=1e-6)
    paths = sb.sample_paths(500, n_steps=10, rng=1)
    assert paths.shape == (500, 11, 2)
    # endpoints lie on the data
    assert np.min(np.abs(paths[:, 0, None, :] - x0[None]).sum(-1), axis=1).max() < 1e-9
    mid = sb.marginal(0.5, n=4000, rng=2).mean(0)
    assert mid == pytest.approx([1.5 + x0[:, 0].mean() / 2 + (x1[:, 0].mean() - 3) / 2,
                                 (x0[:, 1].mean() + x1[:, 1].mean()) / 2], abs=0.1)


# --- ProlifOT ---------------------------------------------------------------

def _drifting_growing(v=np.array([0.4, 0.0]), g=0.3, days=(0, 1, 2, 3), n=150):
    snaps = [rng.normal(size=(n, 2)) * 0.25 + v * t for t in days]
    masses = [np.exp(g * t) for t in days]
    return snaps, list(days), masses


def test_prolifot_recovers_drift_and_growth():
    snaps, days, masses = _drifting_growing()
    m = po.ProlifOT(eps=0.02, rho=20.0).fit(snaps, days, masses)
    assert np.allclose(m.velocity([[1.2, 0.0]])[0], [0.4, 0.0], atol=0.1)
    assert m.growth([[1.2, 0.0]])[0] == pytest.approx(0.3, abs=0.06)


def test_prolifot_forecast_mass_and_risk():
    snaps, days, masses = _drifting_growing()
    m = po.ProlifOT(eps=0.02, rho=20.0).fit(snaps, days, masses)
    fc = m.forecast(5.0, n_ensemble=20, n_particles=150, rng=0)
    lo, med, hi = fc.quantiles()[:, -1]
    assert lo <= med <= hi
    assert med == pytest.approx(np.exp(0.3 * 5), rel=0.15)
    assert fc.prob_below(1.0) == 0.0 and fc.prob_below(100.0) == 1.0


def test_stall_detection():
    # growth that collapses once cells drift past x = 1
    times = np.linspace(0, 6, 61)
    mass = np.exp(np.minimum(times, 3.0) * 0.5)[None, :].repeat(3, 0)
    fc = po.Forecast(times, mass, np.zeros((1, 2)), np.ones(1))
    assert fc.stall_time() == pytest.approx(3.0, abs=0.15)
