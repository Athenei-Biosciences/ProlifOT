"""ProlifOT: forecasting a proliferating cell population from time-course snapshots.

Model. The culture is an unnormalised measure rho_t on cell-state space. Between
observations it evolves by a Markov transport-and-growth step: a cell in state x
moves to a new state and leaves exp(g h) descendants. In the continuum limit this
is the drift-diffusion-reaction equation of Wasserstein-Fisher-Rao transport,

    d rho_t = [ -div(rho_t v) + (sigma^2 / 2) Lap rho_t + g rho_t ] dt,

but a Markov step also captures what a drift cannot: a subpopulation switching
abruptly to another state (proliferative -> differentiated), which is what
makes cultures stall.

Fitting. Consecutive snapshots are coupled by unbalanced entropic OT
(atheneiot.PopulationTrajectory). Row i of a coupling is an empirical transition
law for observed cell i (where its descendants go) and its row mass gives its
log-growth rate g_i.

Forecasting. A particle at x picks an observed cell i with probability
proportional to a Gaussian kernel K(x, x_i) (recent intervals weigh more),
draws a descendant j from row i of the coupling, moves by y_j - x_i and is
reweighted by exp(g_i h). The growth rates are shifted by one constant so that a
step from the last snapshot reproduces the population growth observed over the
last interval. An ensemble of such runs gives prediction intervals.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import atheneiot as aot


def _kernel(xq, X, bw, w):
    K = np.exp(-aot.sqeuclidean(xq, X) / (2 * bw**2)) * w[None, :]
    s = K.sum(1, keepdims=True)
    # a query far from every observed cell falls back to its nearest neighbour
    far = s[:, 0] < 1e-200
    if far.any():
        nn = np.argmin(aot.sqeuclidean(xq[far], X), axis=1)
        K[far] = 0.0
        K[np.nonzero(far)[0], nn] = 1.0
        s = K.sum(1, keepdims=True)
    return K / s


def _sample_rows(W, rng):
    """One categorical draw per row of a row-stochastic matrix."""
    c = np.cumsum(W, axis=1)
    u = rng.random((W.shape[0], 1)) * c[:, -1:]
    return np.minimum((c < u).sum(1), W.shape[1] - 1)


@dataclass
class Forecast:
    """Result of ProlifOT.forecast.

    times: forecast grid.  mass: (n_ensemble, n_times) population size per run.
    particles, weights: cell states and masses at the final time (first run).
    """
    times: np.ndarray
    mass: np.ndarray
    particles: np.ndarray
    weights: np.ndarray

    def quantiles(self, q=(0.1, 0.5, 0.9)) -> np.ndarray:
        """Quantiles of population size over the ensemble, shape (len(q), n_times)."""
        return np.quantile(self.mass, q, axis=0)

    def prob_below(self, target: float, t: float | None = None) -> float:
        """Probability that population size at time t (default: last) is below target."""
        k = -1 if t is None else int(np.argmin(np.abs(self.times - t)))
        return float(np.mean(self.mass[:, k] < target))

    def growth_rate(self) -> np.ndarray:
        """Median population growth rate d log N / dt on the forecast grid."""
        med = np.median(self.mass, axis=0)
        return np.gradient(np.log(med), self.times)

    def stall_time(self, fraction: float = 0.5, reference: float | None = None) -> float | None:
        """First time the median growth rate drops below ``fraction`` of the
        reference rate (default: the rate at the start of the forecast)."""
        r = self.growth_rate()
        ref = r[0] if reference is None else reference
        if ref <= 0:
            return float(self.times[0])
        idx = np.nonzero(r < fraction * ref)[0]
        return float(self.times[idx[0]]) if len(idx) else None


@dataclass
class ProlifOT:
    """Prediction engine for proliferating cell populations.

    eps, rho: entropic and marginal relaxation for the couplings (see atheneiot).
    bandwidth: kernel bandwidth in state space. None: median distance to the
        10th nearest observed cell.
    recency: weight multiplier per interval back in time (1 = all intervals equal).
    sigma: extra state noise per sqrt(time unit) added at each step (default 0).
    """
    eps: float = 0.05
    rho: float = 10.0
    bandwidth: float | None = None
    recency: float = 0.25
    sigma: float = 0.0
    trajectory: aot.PopulationTrajectory = field(init=False, repr=False)

    def fit(self, snapshots, times, masses, growth_prior=None):
        """snapshots: list of (n_k, d) cell-state arrays.  times: increasing.
        masses: population size at each time (e.g. viable cell density).
        growth_prior: optional callable x -> prior log-growth rate per cell."""
        tr = aot.PopulationTrajectory(eps=self.eps, rho=self.rho).fit(
            snapshots, times, masses=masses, growth_prior=growth_prior)
        self.trajectory = tr
        K = len(tr.times) - 1
        self._dt = float(tr.times[-1] - tr.times[-2])
        src, w, g, rows, scale, disp = [], [], [], [], [], []
        for k in range(K):
            P = tr.couplings[k].plan
            dt = tr.times[k + 1] - tr.times[k]
            src.append(tr.snapshots[k])
            w.append(np.full(len(P), self.recency ** (K - 1 - k)))
            g.append(tr.growth_rates[k])
            rows += [(k, i) for i in range(len(P))]
            scale.append(np.full(len(P), self._dt / dt))
            disp.append((aot.barycentric_map(P, tr.snapshots[k + 1]) - tr.snapshots[k]) / dt)
        self._X = np.vstack(src)
        self._w = np.concatenate(w)
        self._g = np.concatenate(g)
        self._rows = rows
        self._scale = np.concatenate(scale)
        self._v = np.vstack(disp)
        self._cdf = [np.cumsum(c.plan / np.maximum(c.plan.sum(1, keepdims=True), 1e-300), axis=1)
                     for c in tr.couplings]
        if self.bandwidth is None:
            sub = self._X[np.random.default_rng(0).choice(len(self._X), min(500, len(self._X)), replace=False)]
            d = np.sort(np.sqrt(aot.sqeuclidean(sub, sub)), axis=1)
            self.bandwidth = float(np.median(d[:, min(10, d.shape[1] - 1)]))
        # mass calibration on the last snapshot, where forecasts start
        y, b = tr.snapshots[-1], tr.weights[-1]
        r_obs = np.log(b.sum() / tr.weights[-2].sum()) / self._dt
        Kn = _kernel(y, self._X, self.bandwidth, self._w)
        r_mod = np.log(np.sum(b * (Kn @ np.exp(self._g * self._dt))) / b.sum()) / self._dt
        self._g_shift = float(r_obs - r_mod)
        return self

    def growth(self, x) -> np.ndarray:
        """Expected net growth rate g(x) per unit time at states x."""
        x = np.atleast_2d(np.asarray(x, float))
        Kn = _kernel(x, self._X, self.bandwidth, self._w)
        return np.log(Kn @ np.exp((self._g + self._g_shift) * self._dt)) / self._dt

    def velocity(self, x) -> np.ndarray:
        """Expected state velocity v(x): mean displacement of descendants per unit time."""
        x = np.atleast_2d(np.asarray(x, float))
        return _kernel(x, self._X, self.bandwidth, self._w) @ self._v

    def _step(self, X, w, rng):
        tr = self.trajectory
        idx = _sample_rows(_kernel(X, self._X, self.bandwidth, self._w), rng)
        newX = np.empty_like(X)
        u = rng.random(len(X))
        for n, s in enumerate(idx):
            k, i = self._rows[s]
            c = self._cdf[k][i]
            j = min(int(np.searchsorted(c, u[n] * c[-1])), len(c) - 1)
            newX[n] = X[n] + (tr.snapshots[k + 1][j] - tr.snapshots[k][i]) * self._scale[s]
        if self.sigma > 0:
            newX += self.sigma * np.sqrt(self._dt) * rng.normal(size=X.shape)
        return newX, w * np.exp((self._g[idx] + self._g_shift) * self._dt)

    def forecast(self, t_end: float, n_ensemble: int = 50, n_particles: int = 300,
                 grid: float = 0.25, rng=None) -> Forecast:
        """Simulate the population from the last snapshot to t_end.

        Steps have the length of the last observed interval; population size is
        interpolated log-linearly onto a grid of spacing ``grid``."""
        rng = np.random.default_rng(rng)
        tr = self.trajectory
        t0, h = float(tr.times[-1]), self._dt
        n_steps = max(1, int(np.ceil((t_end - t0) / h - 1e-9)))
        t_steps = t0 + h * np.arange(n_steps + 1)
        times = np.arange(t0, t_end + 1e-9, grid)
        y, b = tr.snapshots[-1], tr.weights[-1]
        mass = np.empty((n_ensemble, len(times)))
        for e in range(n_ensemble):
            X = y[rng.choice(len(y), size=n_particles, replace=True)].copy()
            w = np.full(n_particles, b.sum() / n_particles)
            m, states = [w.sum()], [(X, w)]
            for _ in range(n_steps):
                X, w = self._step(X, w, rng)
                m.append(w.sum())
                states.append((X, w))
            mass[e] = np.exp(np.interp(times, t_steps, np.log(m)))
            if e == 0:
                X0, w0 = states[int(np.argmin(np.abs(t_steps - t_end)))]
        return Forecast(times, mass, X0, w0)

    def score(self, snapshot, mass, t: float, **kw) -> dict:
        """Compare a forecast with an observed snapshot at time t: relative error
        in population size and Sinkhorn divergence between cell-state distributions."""
        fc = self.forecast(t, **kw)
        med = float(np.median(fc.mass[:, -1]))
        return {
            "mass_rel_error": (med - mass) / mass,
            "state_divergence": aot.sinkhorn_divergence(
                fc.particles, snapshot, fc.weights / fc.weights.sum(), None, eps=0.05),
        }
