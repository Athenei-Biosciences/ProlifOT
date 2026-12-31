"""Backtest on the 100 ProlifOT-Gym runs: stored baseline submissions plus two post-hoc
variants of ProlifOT (metabolic cap; cap + split-conformal intervals, cross-fitted)."""
import json, math, numpy as np
from prolifot_gym.sim import make_run, OBS_DAYS
from prolifot_gym.agent import glucose_cap
from prolifot_gym.scoring import score, weighted_interval_score_log, NO_STALL

rows = [json.loads(l) for l in open("/home/claude/prolifot-gym/results/baselines.jsonl")]
by = {}
for r in rows: by.setdefault(r["agent"], {})[r["seed"]] = r

def conformal(subs, truths, seeds, alpha=0.2):
    """Cross-fitted split conformal on log scale: fit the width multiplier on the other half of seeds."""
    out = {}
    for half in (0, 1):
        cal = [s for s in seeds if s % 2 != half]
        sc = []
        for s in cal:
            m, lo, hi, y = subs[s]["median"], subs[s]["lo"], subs[s]["hi"], truths[s]["N_final"]
            hw = max((math.log(hi) - math.log(lo)) / 2, 1e-6)
            sc.append(abs(math.log(y / m)) / hw)
        n = len(sc); c = float(np.quantile(sc, min(1, math.ceil((n + 1) * (1 - alpha)) / n)))
        for s in seeds:
            if s % 2 == half:
                d = dict(subs[s]); hw = max((math.log(d["hi"]) - math.log(d["lo"])) / 2, 1e-6)
                d["lo"], d["hi"] = d["median"] * math.exp(-c * hw), d["median"] * math.exp(c * hw)
                out[s] = d
    return out

seeds = sorted(by["prolifot"])
truths = {s: by["prolifot"][s]["truth"] for s in seeds}
targets = {s: by["prolifot"][s]["target"] for s in seeds}
regime = {s: by["prolifot"][s]["regime"] for s in seeds}
agents = {a: {s: by[a][s]["submission"] for s in seeds} for a in ["exp_last", "logistic", "compartment_trend", "prolifot", "oracle"]}
capped = {}
for s in seeds:
    run = make_run(s)
    capped[s], _ = glucose_cap(agents["prolifot"][s], list(OBS_DAYS), run.density_obs, run.glucose_obs, run.target)
agents["prolifot+cap"] = capped
agents["prolifot+cap+conformal"] = conformal(capped, truths, seeds)
agents["compartment_trend+cap+conformal"] = conformal({s: glucose_cap(agents["compartment_trend"][s], list(OBS_DAYS), make_run(s).density_obs, make_run(s).glucose_obs, targets[s])[0] for s in seeds}, truths, seeds)

def metrics(subs, sel):
    E=[];C=[];W=[];S=[];B=[];R=[]
    for s in sel:
        sub, tr = subs[s], truths[s]; y = tr["N_final"]
        res = score(sub, tr, targets[s], version=2)
        E.append(abs(math.log(sub["median"] / y))); C.append(sub["lo"] <= y <= sub["hi"])
        W.append(res["wis"]); R.append(res["reward"])
        st = tr["stall_day"] if tr["stall_day"] is not None else NO_STALL
        sp = sub["stall_day"] if sub.get("stall_day") is not None else NO_STALL
        S.append(abs(sp - st)); B.append((sub["p_meet"] - float(tr["meets_target"])) ** 2)
    return dict(abs_log_err=float(np.mean(E)), coverage=float(np.mean(C)), wis=float(np.mean(W)), stall_mae=float(np.mean(S)), brier=float(np.mean(B)), reward=float(np.mean(R)),
                reward_ci=float(1.96*np.std(R)/np.sqrt(len(R))))
out = {}
for a, subs in agents.items():
    out[a] = {"all": metrics(subs, seeds)}
    for rg in ["steady", "plateau", "accelerating", "feed_shock"]:
        out[a][rg] = metrics(subs, [s for s in seeds if regime[s] == rg])
json.dump(out, open("results/benchmark.json", "w"), indent=1)
print(f"{'agent':34s} {'|log e|':>8s} {'cov':>5s} {'WIS':>6s} {'stallMAE':>8s} {'Brier':>6s} {'reward':>7s}")
for a, m in out.items():
    x = m["all"]; print(f"{a:34s} {x['abs_log_err']:8.3f} {x['coverage']:5.2f} {x['wis']:6.3f} {x['stall_mae']:8.2f} {x['brier']:6.3f} {x['reward']:7.3f}")
print("\n|log err| by regime")
for a, m in out.items(): print(f"{a:34s}", " ".join(f"{m[r]['abs_log_err']:.2f}" for r in ["steady","plateau","accelerating","feed_shock"]))
