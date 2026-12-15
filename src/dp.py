"""Almgren-Chriss adapté à un marché peu liquide : programmation dynamique à régimes.

État (t, x, k) : barre t, inventaire restant x, régime de liquidité k.
Action : taille d'ordre n ∈ [0, x]. Exécution partielle : f = min(n, rho V_t), V_t aléatoire
(zéro avec probabilité z_k). Coût de la barre (MAD) :

    c_k(x, f) = h_k f + eta_k f² + lambda (P sigma_k)² (x - f)²

h_k demi-fourchette, eta_k impact temporaire, dernier terme = pénalité de risque sur
l'inventaire restant. Le résidu en fin de séance est cédé sur le marché de blocs avec une
décote delta : V_N(x) = delta P x. Équation de Bellman :

    V_t(x, k) = min_n E_V [ c_k(x, f) + sum_k' P_kk' V_{t+1}(x - f, k') ]

On stocke Q_t(k, x, n). En information incomplète (régime caché), la politique QMDP
choisit n = argmin_n sum_k pi_t(k) Q_t(k, x, n), où pi_t est la croyance filtrée du HMM.
"""
from dataclasses import dataclass

import numpy as np

from . import config as C
from . import market as mk


@dataclass
class DPPolicy:
    grid: np.ndarray     # (G,) inventaires et tailles d'ordre
    Q: np.ndarray        # (N, K, G, G) coût-à-venir, inf si n > x
    V: np.ndarray        # (N + 1, K, G)

    @property
    def K(self):
        return self.Q.shape[1]

    def order(self, t, x, belief):
        """Ordre QMDP pour des inventaires x (D,) et croyances belief (D, K)."""
        G = len(self.grid)
        gi = np.clip(np.rint(x / self.grid[-1] * (G - 1)).astype(int), 0, G - 1)
        Qt = self.Q[t][:, gi, :]                       # (K, D, G)
        exp_q = np.einsum("dk,kda->da", belief, np.where(np.isfinite(Qt), Qt, 1e30))
        a = exp_q.argmin(1)
        return np.minimum(self.grid[a], x)

    def schedule(self, k_path=None, t0=0):
        """Trajectoire espérée sans aléa de volume (pour illustration)."""
        raise NotImplementedError


def solve(params: mk.RegimeParams, X, lam, rho=C.PARTICIPATION_CAP, theta=1.0,
          block_discount=0.03, n_bars=C.N_BARS, G=C.DP_GRID, J=C.DP_VOLUME_NODES,
          unconstrained=False, half_spread=True):
    K = params.K
    grid = np.linspace(0.0, X, G)
    u = mk.intraday_profile(n_bars)
    h = params.spread / 2 if half_spread else np.zeros(K)
    eta = params.impact(theta)
    q = lam * (params.price * params.sigma_bar) ** 2
    Q = np.full((n_bars, K, G, G), np.inf, dtype=np.float64)
    V = np.zeros((n_bars + 1, K, G))
    V[n_bars] = block_discount * params.price * grid[None, :]
    xg = grid[:, None, None]                 # x
    na = grid[None, :, None]                 # n
    feasible = (na <= xg + 1e-9)[..., 0]     # (G, G)
    for t in range(n_bars - 1, -1, -1):
        W = params.P @ V[t + 1]              # (K, G) : E[V_{t+1}(., k') | k]
        if unconstrained:
            vals, w = np.full((K, 1), np.inf), np.ones((K, 1))
        else:
            vals, w = params.volume_nodes(t, J, u)
        for k in range(K):
            f = np.minimum(na, rho * vals[k][None, None, :])          # (1, G, J)
            f = np.minimum(f, xg)                                       # (G, G, J)
            rem = xg - f
            cont = np.interp(rem, grid, W[k])
            c = h[k] * f + eta[k] * f ** 2 + q[k] * rem ** 2 + cont
            Qk = (c * w[k][None, None, :]).sum(-1)
            Q[t, k] = np.where(feasible, Qk, np.inf)
        V[t] = Q[t].min(-1)
    return DPPolicy(grid=grid, Q=Q, V=V)


def risk_aversion(params: mk.RegimeParams, kappa_T, theta=1.0, n_bars=C.N_BARS, ref_state=1):
    """lambda tel que l'urgence d'Almgren-Chriss vaille kappa_T dans le régime de référence."""
    from .almgren_chriss import q_from_kappa
    eta = params.impact(theta)[ref_state]
    q = q_from_kappa(kappa_T / n_bars, eta)
    return q / (params.price * params.sigma_bar[ref_state]) ** 2
