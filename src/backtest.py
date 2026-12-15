"""Simulation vectorisée de l'exécution d'un ordre de vente sur D journées.

Pour chaque barre t : ordre n_t, exécution f_t = min(n_t, floor(rho V_t), x_t)
(rien si la valeur est réservée, cours hors ±6 %), prix moyen
p_t = mid_t - s_t / 2 - eta_{R_t} f_t, puis impact permanent mid -= gamma f_t.
Le résidu final est cédé sur le marché de blocs à mid_N (1 - delta).

Implementation shortfall (points de base) : IS = 1e4 (X P_0 - produit) / (X P_0).
"""
import numpy as np
import pandas as pd

from . import config as C


def run(strategy, paths, true_params, X, ctx=None, rho=C.PARTICIPATION_CAP, theta=1.0,
        perm_ratio=0.2, block_discount=0.03, record=False):
    D, N = paths.regime.shape
    ctx = {} if ctx is None else ctx
    ctx.setdefault("regime", paths.regime)
    P0 = paths.price0
    mid_ex = paths.mid_path()                                  # (D, N+1) exogène
    eta = true_params.impact(theta)[paths.regime]              # (D, N)
    gamma = perm_ratio * true_params.impact(theta)[1]
    cap = np.floor(rho * paths.volume)
    x = np.full(D, float(X))
    perm = np.zeros(D)
    proceeds = np.zeros(D)
    spread_cost = np.zeros(D)
    impact_cost = np.zeros(D)
    traj = np.zeros((D, N + 1)) if record else None
    if record:
        traj[:, 0] = x
    for t in range(N):
        mid = mid_ex[:, t] - perm
        halted = np.abs(mid / P0 - 1) > C.PRICE_LIMIT
        n = np.clip(strategy.order(t, x, ctx), 0, None)
        f = np.minimum(np.minimum(n, cap[:, t]), x)
        f = np.where(halted, 0.0, np.floor(f + 1e-9))
        price = mid - paths.spread[:, t] / 2 - eta[:, t] * f
        proceeds += f * price
        spread_cost += f * paths.spread[:, t] / 2
        impact_cost += eta[:, t] * f ** 2
        perm += gamma * f
        x -= f
        if record:
            traj[:, t + 1] = x
    mid_end = mid_ex[:, N] - perm
    block_cost = x * mid_end * block_discount
    proceeds += x * mid_end * (1 - block_discount)
    notional = X * P0
    out = {
        "IS_bps": 1e4 * (notional - proceeds) / notional,
        "spread_bps": 1e4 * spread_cost / notional,
        "impact_bps": 1e4 * impact_cost / notional,
        "block_bps": 1e4 * block_cost / notional,
        "residual_pct": 100 * x / X,
    }
    if record:
        out["traj"] = traj
    return out


def summarize(name, res, alpha=0.95):
    IS = res["IS_bps"]
    var = np.quantile(IS, alpha)
    return {
        "stratégie": name,
        "IS moyen (bps)": IS.mean(),
        "IS écart-type (bps)": IS.std(),
        f"CVaR {int(alpha*100)} % (bps)": IS[IS >= var].mean(),
        "fourchette (bps)": res["spread_bps"].mean(),
        "impact (bps)": res["impact_bps"].mean(),
        "décote blocs (bps)": res["block_bps"].mean(),
        "résidu en blocs (%)": res["residual_pct"].mean(),
        "jours avec résidu (%)": 100 * (res["residual_pct"] > 0.5).mean(),
    }


def paired_test(a, b):
    """Différence moyenne a - b (bps), IC 95 % et statistique t appariée (mêmes scénarios)."""
    d = a - b
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {"diff": d.mean(), "ic_bas": d.mean() - 1.96 * se, "ic_haut": d.mean() + 1.96 * se,
            "t": d.mean() / se}
