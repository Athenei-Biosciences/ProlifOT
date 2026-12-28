"""Wasserstein-Fisher-Rao (Hellinger-Kantorovich) geometry.

WFR is the natural distance between unnormalised measures: mass can move
(Wasserstein part) and be created or destroyed (Fisher-Rao part). It is the
geometry of a population that divides and dies while it changes state.

Static formulation (Chizat, Peyre, Schmitzer, Vialard 2018; Liero, Mielke,
Savare 2018), with length scale delta:

    WFR_delta^2(mu, nu) = 4 delta^2 min_gamma [ int c dgamma
                          + KL(gamma_0 | mu) + KL(gamma_1 | nu) ],
    c(x, y) = -2 log cos( min(|x - y| / (2 delta), pi/2) ),

with KL the generalised Kullback-Leibler divergence on unnormalised measures.
Two analytical cases fix the normalisation:
    same point, masses a and b:  WFR^2 = 4 delta^2 (sqrt a - sqrt b)^2
    unit masses at distance d:   WFR^2 = 8 delta^2 (1 - cos(d / (2 delta)))  for d < pi delta
                                 (-> d^2 as delta -> inf, the W_2 limit).
"""
from __future__ import annotations

import numpy as np
import atheneiot as aot

_BIG = 1e6


def wfr_cost(x, y, delta: float) -> np.ndarray:
    """Cost c(x, y) = -2 log cos(min(|x-y|/(2 delta), pi/2)); pairs farther than
    pi*delta apart get a large finite cost (no transport between them)."""
    theta = aot.euclidean(x, y) / (2.0 * delta)
    with np.errstate(divide="ignore"):
        c = -2.0 * np.log(np.cos(np.minimum(theta, np.pi / 2)))
    return np.where(theta >= np.pi / 2 - 1e-9, _BIG, c)


def _gkl(p, q) -> float:
    p = np.maximum(np.asarray(p, float), 1e-300)
    return float(np.sum(p * np.log(p / q) - p + q))


def wfr_plan(x, y, a, b, delta: float, eps: float = 1e-3, max_iter: int = 20000):
    """Entropic approximation of the optimal WFR plan (unbalanced Sinkhorn with rho = 1).

    eps is relative to the median finite cost, so the same value works at any delta."""
    C = wfr_cost(x, y, delta)
    fin = C[C < _BIG]
    scale = float(np.median(fin)) if fin.size and np.median(fin) > 0 else 1.0
    return aot.sinkhorn_unbalanced(np.asarray(a, float), np.asarray(b, float), C, eps * scale,
                                   rho=1.0, max_iter=max_iter)


def wfr_distance(x, y, a=None, b=None, delta: float = 1.0, eps: float = 1e-3) -> float:
    """WFR_delta between sum_i a_i delta_{x_i} and sum_j b_j delta_{y_j}.

    Weights need not sum to one; their totals are the population sizes.
    The entropic plan is evaluated on the unregularised objective, so the
    result converges to WFR as eps -> 0.
    """
    x, y = np.atleast_2d(np.asarray(x, float)), np.atleast_2d(np.asarray(y, float))
    a = aot.uniform(len(x)) if a is None else np.asarray(a, float)
    b = aot.uniform(len(y)) if b is None else np.asarray(b, float)
    res = wfr_plan(x, y, a, b, delta, eps)
    P = res.plan
    C = wfr_cost(x, y, delta)
    val = float((P * np.where(C >= _BIG, 0.0, C)).sum()) + _gkl(P.sum(1), a) + _gkl(P.sum(0), b)
    return float(np.sqrt(max(4.0 * delta**2 * val, 0.0)))
