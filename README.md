# ProlifOT

**Forecasting proliferating cell populations with optimal transport.** ProlifOT is the prediction engine of [ATHENEI](https://athenei.framer.website). From time-course snapshots of a culture, it estimates where cells are heading in state space and how fast they grow, then forecasts population size with prediction intervals, when growth will stall, and the risk of missing a harvest target.

```bash
pip install prolifot
```

Built on [`atheneiot`](https://github.com/Athenei-Biosciences/AtheneiOT) (installed automatically), NumPy and SciPy.

## Quick start

```python
import prolifot as po

# snapshots: list of (n_cells, n_features) arrays, one per sampling day
# masses: viable cell density at each day
model = po.ProlifOT(rho=300.0, recency=0.05).fit(snapshots, days, masses, growth_prior=prior)

fc = model.forecast(t_end=12.0)
lo, med, hi = fc.quantiles()        # 10%, 50%, 90% population size over time
fc.stall_time()                      # when growth drops below half of today's rate
fc.prob_below(target=6.0)            # risk of missing the harvest target
model.growth([[0.75, 0.25]])         # net growth rate at a cell state
model.velocity([[0.75, 0.25]])       # where cells in that state are heading
```

![Forecast of a run that stalls](examples/forecast_run.png)

## The mathematics

**Wasserstein–Fisher–Rao geometry.** A culture is an unnormalised measure: cells move in state space and divide or die. The natural distance is WFR (Hellinger–Kantorovich), which `wfr_distance` computes in its static form with length scale $\delta$:

$$\mathrm{WFR}_\delta^2(\mu,\nu) = 4\delta^2 \min_\gamma \Big[\int c\,d\gamma + \mathrm{KL}(\gamma_0\,|\,\mu) + \mathrm{KL}(\gamma_1\,|\,\nu)\Big], \qquad c(x,y) = -2\log\cos\!\Big(\min\big(\tfrac{|x-y|}{2\delta}, \tfrac{\pi}{2}\big)\Big).$$

Two closed forms fix the normalisation, and both are tested: pure growth at one point gives $4\delta^2(\sqrt a - \sqrt b)^2$; unit masses at distance $d < \pi\delta$ give $8\delta^2(1 - \cos(d/2\delta))$, which tends to $d^2$ (the $W_2$ limit) as $\delta \to \infty$.

**Schrödinger bridges.** `SchrodingerBridge` gives the most likely stochastic evolution between two snapshots for cells diffusing with volatility $\sigma$: entropic OT with cost $|x-y|^2/2$ and $\varepsilon = \sigma^2\Delta t$, with Brownian-bridge paths $X_s = (1-s)x + sy + \sigma\sqrt{s(1-s)\Delta t}\,\xi$ between coupled endpoints.

**The ProlifOT model.** Between observations the population follows a Markov transport-and-growth step, whose continuum limit is the drift–diffusion–reaction equation of WFR transport,

$$\partial_t \rho = -\nabla\!\cdot(\rho v) + \tfrac{\sigma^2}{2}\Delta\rho + g\rho .$$

A Markov step also captures what a drift cannot: a subpopulation switching abruptly to another state (proliferative → differentiated), which is what makes cultures stall.

- **Fit.** Consecutive snapshots are coupled by unbalanced entropic OT. Row $i$ of a coupling is the transition law of observed cell $i$, and its row mass gives the log-growth rate $g_i$. Snapshots alone cannot separate growth from transport, so a `growth_prior` (for example from a proliferation marker) sets the reference and `rho` sets how far the data may depart from it.
- **Forecast.** A particle at $x$ picks an observed cell $i$ with probability $\propto K(x, x_i)$ (recent intervals weigh more), draws a descendant $j$ from row $i$, moves by $y_j - x_i$ and is reweighted by $e^{g_i h}$. One constant shift in $g$ makes a step from the last snapshot reproduce the growth observed over the last interval. An ensemble of runs gives prediction intervals.

**Limitation.** The forecast carries forward the switching and growth rates of the most recent interval. If those rates keep changing, as in the example (switching keeps accelerating, so the true run stalls earlier and lower), the forecast is biased in that direction. Modelling the drift of the rates themselves is the next step.

## API

| Object | What it does |
|---|---|
| `ProlifOT(eps, rho, bandwidth, recency, sigma)` | `.fit(snapshots, times, masses, growth_prior)`, `.forecast(t_end)`, `.growth(x)`, `.velocity(x)`, `.score(snapshot, mass, t)` |
| `Forecast` | `.quantiles()`, `.prob_below(target)`, `.growth_rate()`, `.stall_time()`, `times`, `mass`, `particles`, `weights` |
| `wfr_distance(x, y, a, b, delta)`, `wfr_plan`, `wfr_cost` | Wasserstein–Fisher–Rao geometry |
| `SchrodingerBridge(x0, x1, sigma, dt)` | `.fit()`, `.sample_paths(n)`, `.marginal(s)` |

## Tests and example

```bash
pip install -e ".[test,examples]"
pytest
python examples/forecast_run.py
```

The example uses simulated data.

## Preprint

[`paper/prolifot.pdf`](paper/prolifot.pdf): the model, three propositions (growth is not identifiable from snapshots alone; the forecast carries the last observed rate; WFR closed forms) and a backtest on 100 simulated runs, including where ProlifOT fails and two remedies.

## Citation

```
Segura, J. ProlifOT: Forecasting proliferating cell populations with unbalanced optimal transport. Preprint, ATHENEI, 2026.
```

## License

MIT © Jimena Segura, ATHENEI

## Platform demo

[`demo/platform`](demo/platform) shows ProlifOT and atheneiot inside the ATHENEI platform: day-12 forecasts, stall and harvest-risk alerts, and cell-state trajectories for simulated bioreactor runs.
