"""Simulateur de barres intrajournalières d'une valeur peu liquide.

Le marché est décrit par une chaîne de Markov cachée de régimes de liquidité
R_t ∈ {Liquide, Normal, Sec}. Conditionnellement au régime :

* volume de la barre : V_t = 0 avec probabilité z_k, sinon log-normal de moyenne
  m_k u(t) / (1 - z_k), où u(t) est le profil intrajournalier en U ;
* fourchette : log s_t ~ N(log s_k, 0.2²), arrondie au pas de cotation (≥ 1 tick) ;
* rendement du mid : r_t ~ N(0, σ_k² / N) ;
* seuil de réservation : si le cours sort de ±6 % de la référence, la barre est gelée.

Les barres simulées ont le même format que les données réelles attendues par
`src.data_io` (date, bar, mid, bid, ask, volume), pour pouvoir remplacer
la simulation par de vraies données sans changer le reste du code.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


def tick_size(price):
    """Pas de cotation par tranche de cours (hypothèse, à vérifier dans l'Instruction générale)."""
    price = np.asarray(price, dtype=float)
    return np.where(price < 100, 0.01, np.where(price < 1000, 0.1, 1.0))


def intraday_profile(n_bars=C.N_BARS, amplitude=1.2):
    """Profil de volume en U (moyenne 1) : plus actif à l'ouverture et à la clôture."""
    s = (np.arange(n_bars) + 0.5) / n_bars
    u = 1 + amplitude * (4 * (s - 0.5) ** 2 - 1 / 3)
    return u / u.mean()


def stationary(P):
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmax(np.real(w))])
    return pi / pi.sum()


@dataclass
class RegimeParams:
    """Paramètres d'un profil, régime par régime (vecteurs de longueur K)."""
    P: np.ndarray            # matrice de transition
    zero_prob: np.ndarray    # z_k
    mean_volume: np.ndarray  # m_k : volume moyen par barre (titres)
    vol_disp: np.ndarray     # écart-type du log-volume
    spread: np.ndarray       # fourchette moyenne (MAD)
    spread_disp: np.ndarray
    sigma_bar: np.ndarray    # volatilité par barre (rendement)
    price: float

    @property
    def K(self):
        return len(self.zero_prob)

    def impact(self, theta):
        """Impact temporaire linéaire eta_k (MAD par titre et par titre vendu)."""
        return theta * self.spread / self.mean_volume

    def volume_nodes(self, t, n_nodes=C.DP_VOLUME_NODES, u=None):
        """Quadrature du volume de la barre t par régime : (valeurs, poids), formes (K, J)."""
        u = intraday_profile() if u is None else u
        J = n_nodes
        q = (np.arange(J - 1) + 0.5) / (J - 1)
        from scipy.stats import norm
        eps = norm.ppf(q)
        vals = np.zeros((self.K, J))
        w = np.zeros((self.K, J))
        for k in range(self.K):
            z = self.zero_prob[k]
            m_nz = self.mean_volume[k] * u[t] / max(1 - z, 1e-9)
            s = self.vol_disp[k]
            vals[k, 1:] = m_nz * np.exp(s * eps - s ** 2 / 2)
            w[k, 0] = z
            w[k, 1:] = (1 - z) / (J - 1)
        return vals, w


def true_params(profile: C.StockProfile, drift=1.0):
    """Paramètres « vrais » du simulateur pour un profil (drift multiplie l'écart entre régimes)."""
    vm = C.VOLUME_MULT ** drift
    sm = C.SPREAD_MULT ** drift
    m = profile.adv_shares / C.N_BARS * vm
    return RegimeParams(
        P=C.TRANSITION.copy(),
        zero_prob=np.array(profile.zero_prob, dtype=float),
        mean_volume=m,
        vol_disp=np.full(3, C.VOLUME_DISPERSION),
        spread=profile.price * profile.spread_bps * 1e-4 * sm,
        spread_disp=np.full(3, C.SPREAD_DISPERSION),
        sigma_bar=profile.sigma_daily * C.SIGMA_MULT / np.sqrt(C.N_BARS),
        price=profile.price,
    )


@dataclass
class MarketPaths:
    """Trajectoires de marché exogènes pour D journées de N barres."""
    regime: np.ndarray      # (D, N) int
    volume: np.ndarray      # (D, N) titres échangés par les autres participants
    spread: np.ndarray      # (D, N) MAD, multiple du tick
    ret: np.ndarray         # (D, N) rendement log du mid pendant la barre
    price0: float

    @property
    def D(self):
        return self.regime.shape[0]

    @property
    def N(self):
        return self.regime.shape[1]

    def mid_path(self):
        """Mid au début de chaque barre, sans impact de nos ordres : (D, N+1)."""
        c = np.cumsum(self.ret, axis=1)
        return self.price0 * np.exp(np.concatenate([np.zeros((self.D, 1)), c], axis=1))


def _ar1_noise(shape, phi, rng):
    """Bruit gaussien AR(1) de variance 1 le long de l'axe des barres."""
    e = rng.standard_normal(shape)
    out = np.empty(shape)
    out[:, 0] = e[:, 0]
    for t in range(1, shape[1]):
        out[:, t] = phi * out[:, t - 1] + np.sqrt(1 - phi ** 2) * e[:, t]
    return out


def simulate(params: RegimeParams, n_days, rng, n_bars=C.N_BARS, carry_regime=True,
             misspecified=False):
    """Simule n_days journées. Si carry_regime, le régime persiste d'un jour à l'autre.

    misspecified=True ajoute ce que le HMM ne modélise pas : rendements de Student (4 ddl),
    bruits AR(1) (phi = 0.6) sur le log-volume et le log-spread. Sert aux tests de robustesse.
    """
    K = params.K
    u = intraday_profile(n_bars)
    pi0 = stationary(params.P)
    cum = np.cumsum(params.P, axis=1)
    reg = np.empty((n_days, n_bars), dtype=int)
    state = rng.choice(K, p=pi0)
    for d in range(n_days):
        if not carry_regime:
            state = rng.choice(K, p=pi0)
        for t in range(n_bars):
            reg[d, t] = state
            state = int(np.searchsorted(cum[state], rng.random()))
            state = min(state, K - 1)
    z = params.zero_prob[reg]
    m_nz = params.mean_volume[reg] * u[None, :] / np.maximum(1 - z, 1e-9)
    s = params.vol_disp[reg]
    if misspecified:
        ev, es = _ar1_noise(reg.shape, 0.6, rng), _ar1_noise(reg.shape, 0.6, rng)
        er = rng.standard_t(4, reg.shape) / np.sqrt(2.0)
    else:
        ev, es, er = (rng.standard_normal(reg.shape) for _ in range(3))
    vol = m_nz * np.exp(s * ev - s ** 2 / 2)
    vol = np.where(rng.random(reg.shape) < z, 0.0, np.maximum(np.round(vol), 1.0))
    tick = float(tick_size(params.price))
    sp = params.spread[reg] * np.exp(params.spread_disp[reg] * es
                                     - params.spread_disp[reg] ** 2 / 2)
    sp = np.maximum(np.round(sp / tick), 1) * tick
    ret = params.sigma_bar[reg] * er
    return MarketPaths(regime=reg, volume=vol, spread=sp, ret=ret, price0=params.price)


def to_frame(paths: MarketPaths, start_date="2026-01-05"):
    """Convertit en DataFrame au format « données réelles » (une ligne par barre)."""
    D, N = paths.regime.shape
    mid = paths.mid_path()[:, :N]
    tick = float(tick_size(paths.price0))
    bid = np.floor((mid - paths.spread / 2) / tick) * tick
    ask = bid + paths.spread
    dates = pd.bdate_range(start_date, periods=D)
    times = pd.timedelta_range(C.SESSION_START + ":00", periods=N, freq=f"{C.BAR_MINUTES}min")
    df = pd.DataFrame({
        "date": np.repeat(dates.date, N),
        "time": np.tile([str(t)[-8:-3] for t in times], D),
        "bar": np.tile(np.arange(N), D),
        "mid": mid.ravel().round(4),
        "bid": bid.ravel().round(4),
        "ask": ask.ravel().round(4),
        "volume": paths.volume.ravel().astype(int),
        "regime_true": paths.regime.ravel(),
    })
    return df
