"""Demo data for the ATHENEI platform, computed with atheneiot + prolifot on simulated runs."""
import json, numpy as np
import atheneiot as aot, prolifot as po
from prolifot_gym.sim import make_run, OBS_DAYS, HORIZON
from prolifot_gym.agent import depletion_day

BATCHES = [
 ("BC-127-BATCH-045","BC-127 (chicken adipocyte)","Media optimization","feed_shock",11,"Running"),
 ("BC-127-BATCH-044","BC-127 (chicken adipocyte)","Media optimization","steady",4,"Complete"),
 ("BC-127-BATCH-043","BC-127 (chicken adipocyte)","Media optimization","accelerating",6,"Complete"),
 ("MB-ADI-TRIAL-042","MB-ADI (bovine adipocyte)","Process trial","plateau",9,"Complete"),
 ("HS-PORK-SCALE-156","HS-PORK (porcine myoblast)","Scale-up, 50 L","accelerating",14,"Running"),
 ("MU-GF-OPT-089","MU-GF (murine fibroblast)","Growth-factor screen","steady",20,"Running"),
 ("HF-FAT-PROD-001","HF-FAT (chicken fibroblast)","Production","steady",8,"Complete"),
]
prior = lambda x: 0.45 / (1 + np.exp(-(x[:, 0] - 0.5) / 0.05))
out = []
for name, line, wf, regime, seed, status in BATCHES:
    run = make_run(seed, regime)
    days = list(OBS_DAYS)
    m = po.ProlifOT(eps=0.05, rho=300.0, recency=0.05).fit(run.snapshots, days, run.density_obs, growth_prior=prior)
    fc = m.forecast(HORIZON, n_ensemble=60, n_particles=200, rng=seed)
    lo, med, hi = fc.quantiles()
    dep = depletion_day(days, run.density_obs, run.glucose_obs)
    stall = fc.stall_time()
    if dep is not None:  # glucose cap, as in the ProlifOT-Gym scripted agent
        g = (run.density_obs[-1]/run.density_obs[-2])**(1/1.5)
        cap = run.density_obs[-1]*g**(dep-days[-1])*1.15
        sel = fc.times >= dep
        med = np.where(sel, np.minimum(med, cap), med); hi = np.where(sel, np.minimum(hi, cap*1.3), hi)
        lo = np.minimum(lo, med*0.85); stall = dep if stall is None else min(stall, dep)
        p_miss = float(np.mean(np.minimum(fc.mass[:, -1], cap) < run.target))
    else:
        p_miss = fc.prob_below(run.target)
    # cell-state frames: observed days + atheneiot displacement interpolation between them
    frames = []
    for t in np.arange(0, 6.01, 0.5):
        pts, w = m.trajectory.interpolate(float(t))
        idx = aot.sample(pts, w / w.sum(), 160, rng=int(t * 10) + seed)
        frames.append({"t": float(t), "pts": np.round(idx, 3).tolist()})
    frames.append({"t": 12.0, "forecast": True,
                   "pts": np.round(aot.sample(fc.particles, fc.weights/fc.weights.sum(), 160, rng=seed), 3).tolist()})
    wfr = [round(po.wfr_distance(run.snapshots[k][:80], run.snapshots[k+1][:80], np.full(80, run.density_obs[k]/80), np.full(80, run.density_obs[k+1]/80), delta=0.5, eps=5e-2), 3) for k in range(4)]
    tt = run.t; N = run.N
    truth = [[float(d), float(np.interp(d, tt, N))] for d in np.arange(6, 12.01, 0.25)]
    frac_diff = [round(float(np.mean(s[:, 1] > s[:, 0])), 2) for s in run.snapshots]
    out.append(dict(
        id=name, line=line, workflow=wf, status=status, regime=regime,
        target=round(run.target, 2), obs_days=days,
        density=[round(x, 3) for x in run.density_obs], glucose=[round(x, 2) for x in run.glucose_obs],
        fc_t=np.round(fc.times, 2).tolist(), lo=np.round(lo, 3).tolist(), med=np.round(med, 3).tolist(), hi=np.round(hi, 3).tolist(),
        stall=None if stall is None else round(float(stall), 1),
        depletion=None if dep is None else round(float(dep), 1),
        p_miss=round(p_miss, 2), truth=truth if status == "Complete" else None,
        actual_d12=round(float(N[-1]), 2) if status == "Complete" else None,
        frames=frames, wfr=wfr, frac_diff=frac_diff))
    print(name, regime, "med12=%.2f"%med[-1], "[%.2f,%.2f]"%(lo[-1],hi[-1]), "truth=%.2f"%N[-1], "target=%.2f"%run.target, "stall",stall, "dep",dep, "pmiss",p_miss)
json.dump({"batches": out, "versions": {"atheneiot": aot.__version__, "prolifot": po.__version__}}, open("data.json","w"))
