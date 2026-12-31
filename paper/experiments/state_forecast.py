"""Cell-state forecasts on the ProlifOT-Gym runs: predicted differentiated fraction and
Sinkhorn divergence to the true day-12 population, against persistence of day 6."""
import json, sys, numpy as np, multiprocessing as mp
import prolifot as po, atheneiot as aot
from prolifot_gym.sim import make_run, OBS_DAYS, HORIZON, PROLIF_CENTER, DIFF_CENTER, DT

prior = lambda x: 0.45 / (1 + np.exp(-(x[:, 0] - 0.5) / 0.05))

def truth_cells(run, rng, n=300):
    i = int(round(HORIZON / DT)); fp = run.P[i] / run.N[i]
    isp = rng.random(n) < fp
    return np.where(isp[:, None], rng.normal(PROLIF_CENTER, 0.07, (n, 2)), rng.normal(DIFF_CENTER, 0.08, (n, 2))), 1 - fp

def one(seed):
    run = make_run(seed)
    m = po.ProlifOT(eps=0.05, rho=300.0, recency=0.05).fit(run.snapshots, list(OBS_DAYS), run.density_obs, growth_prior=prior)
    fc = m.forecast(HORIZON, n_ensemble=20, n_particles=150, grid=0.25, rng=seed)
    X, w = fc.particles, fc.weights / fc.weights.sum()
    diff_pred = float(np.sum(w * (X[:, 0] < 0.5)))
    last = run.snapshots[-1]; diff_persist = float(np.mean(last[:, 0] < 0.5))
    rng = np.random.default_rng(1000 + seed)
    Y, diff_true = truth_cells(run, rng)
    sd_pred = float(aot.sinkhorn_divergence(X, Y, w, None, eps=0.05))
    sd_pers = float(aot.sinkhorn_divergence(last, Y, None, None, eps=0.05))
    Y2, _ = truth_cells(run, np.random.default_rng(5000 + seed))
    sd_floor = float(aot.sinkhorn_divergence(Y2, Y, None, None, eps=0.05))
    return dict(seed=seed, regime=run.regime, diff_true=float(diff_true), diff_pred=diff_pred, diff_persist=diff_persist,
                sd_pred=sd_pred, sd_persist=sd_pers, sd_floor=sd_floor)

if __name__ == "__main__":
    with mp.Pool(2) as p:
        out = p.map(one, range(100))
    json.dump(out, open("results/state_forecast.json", "w"), indent=1)
    print("done", len(out))
