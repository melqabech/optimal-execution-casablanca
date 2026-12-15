"""Stratégies d'exécution comparées.

Toutes renvoient, à chaque barre, la taille d'ordre envoyée au marché. Les stratégies
à échéancier (TWAP, VWAP, AC classique) visent un inventaire cible et rattrapent le
retard des barres sans volume ; les stratégies par programmation dynamique recalculent
l'ordre à partir de l'inventaire réellement restant.
"""
import numpy as np

from . import almgren_chriss as ac
from . import market as mk


class ScheduleStrategy:
    """Suit un inventaire cible x_target (N + 1,) avec rattrapage."""
    uses_belief = False

    def __init__(self, name, target):
        self.name = name
        self.target = np.asarray(target, dtype=float)

    def order(self, t, x, ctx):
        return np.maximum(x - self.target[t + 1], 0.0)


def twap(X, N):
    return ScheduleStrategy("TWAP", X * (1 - np.arange(N + 1) / N))


def vwap(X, N):
    u = mk.intraday_profile(N)
    return ScheduleStrategy("VWAP", X * (1 - np.concatenate([[0], np.cumsum(u)]) / u.sum()))


def ac_classic(X, N, params1: mk.RegimeParams, lam, theta):
    """Almgren-Chriss « manuel » : paramètres moyens, sans fourchette ni contrainte de volume."""
    eta = params1.impact(theta)[0]
    q = lam * (params1.price * params1.sigma_bar[0]) ** 2
    return ScheduleStrategy("AC classique", ac.trajectory(X, N, eta, q))


class DPStrategy:
    """Politique de programmation dynamique ; croyance = 'belief' (HMM), 'oracle' ou 'none'."""

    def __init__(self, name, policy, belief="belief"):
        self.name = name
        self.policy = policy
        self.belief = belief
        self.uses_belief = belief == "belief"

    def order(self, t, x, ctx):
        D = len(x)
        if self.belief == "none":
            b = np.ones((D, 1))
        elif self.belief == "oracle":
            b = np.eye(self.policy.K)[ctx["regime"][:, t]]
        else:
            b = ctx["belief"][:, t]
        return self.policy.order(t, x, b)
