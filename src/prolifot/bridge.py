"""Schrodinger bridges between snapshots of a cell population.

Given two snapshots mu_0, mu_1 observed dt apart and cells that diffuse with
volatility sigma, the Schrodinger bridge is the most likely stochastic
evolution between them relative to Brownian motion. Its static form is entropic
optimal transport with cost |x - y|^2 / 2 and regularisation eps = sigma^2 dt
(Follmer 1988; Leonard 2014). Given the coupling, paths are Brownian bridges:

    X_s = (1 - s) x + s y + sigma sqrt(s (1 - s) dt) xi,   s in [0, 1].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import atheneiot as aot


@dataclass
class SchrodingerBridge:
    """Static Schrodinger bridge between two weighted point clouds."""
    x0: np.ndarray
    x1: np.ndarray
    sigma: float
    dt: float = 1.0
    unbalanced_rho: float | None = None

    def fit(self, a=None, b=None):
        self.x0 = np.atleast_2d(np.asarray(self.x0, float))
        self.x1 = np.atleast_2d(np.asarray(self.x1, float))
        self.a = aot.uniform(len(self.x0)) if a is None else np.asarray(a, float)
        self.b = aot.uniform(len(self.x1)) if b is None else np.asarray(b, float)
        M = 0.5 * aot.sqeuclidean(self.x0, self.x1)
        eps = self.sigma**2 * self.dt
        if self.unbalanced_rho is None:
            self.result = aot.sinkhorn(self.a / self.a.sum(), self.b / self.b.sum(), M, eps)
        else:
            self.result = aot.sinkhorn_unbalanced(self.a, self.b, M, eps, self.unbalanced_rho)
        self.plan = self.result.plan
        return self

    def sample_paths(self, n: int, n_steps: int = 20, rng=None) -> np.ndarray:
        """Sample n paths, shape (n, n_steps + 1, d): endpoints drawn from the
        coupling, interiors from the Brownian bridge between them."""
        rng = np.random.default_rng(rng)
        P = self.plan.ravel()
        k = rng.choice(P.size, size=n, p=P / P.sum())
        i, j = np.unravel_index(k, self.plan.shape)
        x, y = self.x0[i], self.x1[j]
        s = np.linspace(0.0, 1.0, n_steps + 1)
        d = x.shape[1]
        # Brownian bridge noise built from a Brownian motion W: B_s = W_s - s W_1
        dW = rng.normal(size=(n, n_steps, d)) * np.sqrt(self.dt / n_steps)
        W = np.concatenate([np.zeros((n, 1, d)), np.cumsum(dW, axis=1)], axis=1)
        B = W - s[None, :, None] * W[:, -1:, :]
        return (1 - s)[None, :, None] * x[:, None, :] + s[None, :, None] * y[:, None, :] + self.sigma * B

    def marginal(self, s: float, n: int = 1000, rng=None) -> np.ndarray:
        """Samples of the bridge marginal at fraction s of the interval."""
        rng = np.random.default_rng(rng)
        P = self.plan.ravel()
        k = rng.choice(P.size, size=n, p=P / P.sum())
        i, j = np.unravel_index(k, self.plan.shape)
        mean = (1 - s) * self.x0[i] + s * self.x1[j]
        return mean + self.sigma * np.sqrt(s * (1 - s) * self.dt) * rng.normal(size=mean.shape)
