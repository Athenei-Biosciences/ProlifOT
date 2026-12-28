"""Forecast a bioreactor run that is about to stall.

Simulated snapshots on days 0-6 in a 2-D cell-state space (x: proliferation
programme, y: differentiation programme). Proliferative cells divide; cells
drift toward the differentiated state, where they stop dividing. ProlifOT fits
the drift and growth fields, forecasts the population to day 12 with a
prediction interval, and reports when growth stalls and the risk of missing a
harvest target.

The forecast carries forward the switching and growth rates of the last
interval. Here the true switching rate keeps rising, so the forecast stalls
later and higher than the truth: the honest failure mode of a model that
extrapolates rates rather than modelling their drift.

Run:  python examples/forecast_run.py
"""
import numpy as np

import prolifot as po

rng = np.random.default_rng(3)
days = [0.0, 1.5, 3.0, 4.5, 6.0]

# Ground truth: proliferative cells P divide at 0.7/day and switch to the
# differentiated state D at a rate that rises over the run; D cells do not divide.
#   P' = (0.7 - lam(t)) P,   D' = lam(t) P,   lam(t) = 0.1 + 0.15 t
t_fine = np.linspace(0, 12, 2401)
P, D = [0.3], [0.0]
for t0, t1 in zip(t_fine[:-1], t_fine[1:]):
    lam, h = 0.1 + 0.15 * t0, t1 - t0
    P.append(P[-1] + h * (0.7 - lam) * P[-1]); D.append(D[-1] + h * lam * P[-1])
P, D = np.array(P), np.array(D)
N = P + D


def snapshot(t, n=250):
    frac_diff = float(np.interp(t, t_fine, D / N))
    k = rng.random(n) < frac_diff
    prolif = rng.normal([0.75, 0.25], 0.07, size=(n, 2))
    diff = rng.normal([0.3, 0.75], 0.08, size=(n, 2))
    return np.where(k[:, None], diff, prolif)


masses = [float(np.interp(d, t_fine, N)) for d in days]
snaps = [snapshot(d) for d in days]

# Growth prior from the proliferation axis; a large rho keeps growth close to it,
# and a small recency forecasts from the most recent interval.
prior = lambda x: 0.7 / (1 + np.exp(-(x[:, 0] - 0.5) / 0.05))
model = po.ProlifOT(eps=0.05, rho=300.0, recency=0.05).fit(snaps, days, masses, growth_prior=prior)
fc = model.forecast(12.0, n_ensemble=40, n_particles=200, rng=0)

lo, med, hi = fc.quantiles()
target = 6.0
print("density on day 6 (observed):", round(masses[-1], 2), "M/mL")
print(f"forecast day 12: {med[-1]:.2f} M/mL  (80% interval {lo[-1]:.2f}-{hi[-1]:.2f}); "
      f"simulated truth {np.interp(12, t_fine, N):.2f}")
print("growth stalls (rate < 50% of today's) around day:", fc.stall_time())
print(f"probability of missing the {target} M/mL harvest target: {fc.prob_below(target):.0%}")
print("WFR distance day 4.5 -> day 6, delta=0.5:",
      round(po.wfr_distance(snaps[3], snaps[4], np.full(250, masses[3] / 250), np.full(250, masses[4] / 250), delta=0.5), 3))

try:
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("pip install matplotlib to draw the figure")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(days, masses, "o-", color="#1d1218", label="observed")
late = t_fine >= 6
ax[0].plot(t_fine[late], N[late], ":", color="#1d1218", label="simulated truth")
ax[0].fill_between(fc.times, lo, hi, color="#c2185b", alpha=0.2, label="80% interval")
ax[0].plot(fc.times, med, color="#c2185b", label="ProlifOT forecast")
ax[0].axhline(target, ls="--", color="grey", label="harvest target")
st = fc.stall_time()
if st:
    ax[0].axvline(st, color="#e0442f", lw=1)
    ax[0].text(st + 0.1, ax[0].get_ylim()[1] * 0.05, "stall", color="#e0442f")
ax[0].set_yscale("log"); ax[0].set_xlabel("day"); ax[0].set_ylabel("viable cells (M/mL)")
ax[0].legend(frameon=False)
ax[1].scatter(snaps[-1][:, 0], snaps[-1][:, 1], s=6, c="#1d1218", alpha=0.4, lw=0, label="day 6, observed")
ax[1].scatter(fc.particles[:, 0], fc.particles[:, 1], s=6, c="#c2185b", alpha=0.5, lw=0, label="day 12, forecast")
ax[1].set_xlabel("proliferation"); ax[1].set_ylabel("differentiation"); ax[1].legend(frameon=False)
fig.tight_layout()
fig.savefig("forecast_run.png", dpi=150)
print("saved forecast_run.png")
