"""HMM à émissions zéro-inflatées pour les régimes de liquidité.

Observation de la barre t : (V_t, s_t, r_t) = volume, fourchette, rendement du mid.
Conditionnellement au régime k, les trois composantes sont indépendantes :

    P(V_t = 0 | k) = z_k ,   log V_t - log u(t) | V_t > 0, k ~ N(mu_k, tau_k²)
    log s_t | k ~ N(a_k, b_k²) ,   r_t | k ~ N(0, sigma_k²)

La masse en zéro est essentielle sur un marché étroit : une barre sans échange
est en soi une information sur la liquidité, qu'un HMM gaussien sur log(1+V)
traite mal (distribution bimodale). Estimation par Baum-Welch (EM), filtrage
en ligne sans regard vers le futur, Viterbi et sélection du nombre d'états par BIC.
"""
from dataclasses import dataclass

import numpy as np

from . import market as mk

LOG2PI = np.log(2 * np.pi)


@dataclass
class Observations:
    """Observations de D journées × N barres."""
    volume: np.ndarray   # (D, N)
    spread: np.ndarray   # (D, N) en MAD
    ret: np.ndarray      # (D, N)

    @classmethod
    def from_paths(cls, paths):
        return cls(paths.volume, paths.spread, paths.ret)

    @property
    def shape(self):
        return self.volume.shape

    def features(self, u=None):
        u = mk.intraday_profile(self.shape[1]) if u is None else u
        zero = self.volume <= 0
        lv = np.where(zero, 0.0, np.log(np.maximum(self.volume, 1)) - np.log(u)[None, :])
        return zero, lv, np.log(self.spread), self.ret


def _norm_logpdf(x, m, v):
    return -0.5 * (LOG2PI + np.log(v) + (x - m) ** 2 / v)


class ZeroInflatedHMM:
    def __init__(self, n_states=3, n_iter=200, tol=1e-6, n_restarts=4, seed=0):
        self.K = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.n_restarts = n_restarts
        self.seed = seed

    # ------------------------------------------------------------ émissions
    def _log_emission(self, feats):
        zero, lv, ls, r = feats
        z, mu, tau2, a, b2, s2 = (self.z_, self.mu_, self.tau2_, self.a_, self.b2_, self.s2_)
        Z = zero[..., None]
        lp_v = np.where(Z, np.log(z), np.log1p(-z) + _norm_logpdf(lv[..., None], mu, tau2))
        return lp_v + _norm_logpdf(ls[..., None], a, b2) + _norm_logpdf(r[..., None], 0.0, s2)

    # ------------------------------------------------------------ forward-backward
    def _forward(self, logB):
        D, N, K = logB.shape
        alpha = np.empty((D, N, K))
        pred = np.empty((D, N, K))
        c = np.empty((D, N))
        m = logB.max(axis=2, keepdims=True)
        B = np.exp(logB - m)
        p = np.broadcast_to(self.pi0_, (D, K))
        for t in range(N):
            pred[:, t] = p
            a = p * B[:, t]
            c[:, t] = a.sum(axis=1)
            alpha[:, t] = a / c[:, t, None]
            p = alpha[:, t] @ self.P_
        loglik = (np.log(c) + m[..., 0]).sum()
        return alpha, pred, c, B, loglik

    def _backward(self, B, c):
        D, N, K = B.shape
        beta = np.ones((D, N, K))
        for t in range(N - 2, -1, -1):
            beta[:, t] = (B[:, t + 1] * beta[:, t + 1]) @ self.P_.T / c[:, t + 1, None]
        return beta

    # ------------------------------------------------------------ estimation
    def _init_params(self, feats, rng, jitter):
        zero, lv, ls, r = feats
        lvz = np.where(zero, lv[~zero].min() - 1, lv)
        score = (lvz - lvz.mean()) / lvz.std() - (ls - ls.mean()) / ls.std()
        score = score + jitter * rng.standard_normal(score.shape)
        qs = np.quantile(score, np.linspace(0, 1, self.K + 1))
        lab = np.clip(np.searchsorted(qs, score, side="right") - 1, 0, self.K - 1)
        lab = self.K - 1 - lab                    # état 0 = plus liquide
        K = self.K
        self.pi0_ = np.full(K, 1 / K)
        self.P_ = np.full((K, K), 0.05 / (K - 1)) + np.eye(K) * (0.95 - 0.05 / (K - 1))
        g = np.eye(K)[lab]
        self._m_step(feats, g, None)

    def _m_step(self, feats, gamma, xi_sum):
        zero, lv, ls, r = feats
        eps = 1e-6
        G = gamma.reshape(-1, self.K)
        nz = (~zero).reshape(-1, 1)
        w = G.sum(0) + eps
        wnz = (G * nz).sum(0) + eps
        self.z_ = np.clip((G * ~nz).sum(0) / w, 1e-4, 1 - 1e-4)
        lvf, lsf, rf = lv.reshape(-1, 1), ls.reshape(-1, 1), r.reshape(-1, 1)
        self.mu_ = (G * nz * lvf).sum(0) / wnz
        self.tau2_ = np.maximum((G * nz * (lvf - self.mu_) ** 2).sum(0) / wnz, 1e-4)
        self.a_ = (G * lsf).sum(0) / w
        self.b2_ = np.maximum((G * (lsf - self.a_) ** 2).sum(0) / w, 1e-5)
        self.s2_ = np.maximum((G * rf ** 2).sum(0) / w, 1e-12)
        if xi_sum is not None:
            self.pi0_ = gamma[:, 0].mean(0)
            self.P_ = xi_sum / xi_sum.sum(1, keepdims=True)

    def _em(self, feats):
        prev = -np.inf
        hist = []
        for _ in range(self.n_iter):
            logB = self._log_emission(feats)
            alpha, _, c, B, ll = self._forward(logB)
            beta = self._backward(B, c)
            gamma = alpha * beta
            gamma /= gamma.sum(2, keepdims=True)
            # xi_t(i,j) ∝ alpha_t(i) P_ij B_{t+1}(j) beta_{t+1}(j) / c_{t+1}
            bb = B[:, 1:] * beta[:, 1:] / c[:, 1:, None]
            xi_sum = np.einsum("dti,dtj->ij", alpha[:, :-1], bb) * self.P_
            hist.append(ll)
            self._m_step(feats, gamma, xi_sum)
            if ll - prev < self.tol * abs(ll):
                break
            prev = ll
        return ll, hist

    def fit(self, obs: Observations):
        feats = obs.features()
        rng = np.random.default_rng(self.seed)
        best = None
        for i in range(self.n_restarts):
            self._init_params(feats, rng, jitter=0.0 if i == 0 else 0.5)
            ll, hist = self._em(feats)
            if best is None or ll > best[0]:
                best = (ll, hist, self._get())
        self._set(best[2])
        self.loglik_, self.history_ = best[0], best[1]
        self._sort_states()
        self.loglik_ = self.score(obs)
        self.n_obs_ = obs.volume.size
        return self

    def _get(self):
        return {k: getattr(self, k).copy() for k in ("pi0_", "P_", "z_", "mu_", "tau2_", "a_", "b2_", "s2_")}

    def _set(self, d):
        for k, v in d.items():
            setattr(self, k, v.copy())

    def _sort_states(self):
        """Ordonne les états par volume moyen décroissant (0 = Liquide)."""
        o = np.argsort(-self.mean_volume)
        for k in ("pi0_", "z_", "mu_", "tau2_", "a_", "b2_", "s2_"):
            setattr(self, k, getattr(self, k)[o])
        self.P_ = self.P_[np.ix_(o, o)]

    # ------------------------------------------------------------ inférence
    @property
    def mean_volume(self):
        return (1 - self.z_) * np.exp(self.mu_ + self.tau2_ / 2)

    def score(self, obs):
        return self._forward(self._log_emission(obs.features()))[-1]

    def n_params(self):
        K = self.K
        return (K - 1) + K * (K - 1) + 6 * K

    def bic(self, obs):
        return -2 * self.score(obs) + self.n_params() * np.log(obs.volume.size)

    def filter(self, obs):
        """Croyances filtrées P(R_t | F_t) et prédictives P(R_t | F_{t-1}), formes (D, N, K)."""
        alpha, pred, *_ = self._forward(self._log_emission(obs.features()))
        return alpha, pred

    def smooth(self, obs):
        logB = self._log_emission(obs.features())
        alpha, _, c, B, _ = self._forward(logB)
        g = alpha * self._backward(B, c)
        return g / g.sum(2, keepdims=True)

    def viterbi(self, obs):
        logB = self._log_emission(obs.features())
        D, N, K = logB.shape
        lP = np.log(self.P_)
        delta = np.log(self.pi0_) + logB[:, 0]
        psi = np.zeros((D, N, K), dtype=int)
        for t in range(1, N):
            s = delta[:, :, None] + lP[None]
            psi[:, t] = s.argmax(1)
            delta = s.max(1) + logB[:, t]
        path = np.empty((D, N), dtype=int)
        path[:, -1] = delta.argmax(1)
        for t in range(N - 1, 0, -1):
            path[:, t - 1] = np.take_along_axis(psi[:, t], path[:, t:t + 1], 1)[:, 0]
        return path

    def to_regime_params(self, price):
        """Paramètres estimés au format du simulateur, pour le contrôle optimal."""
        return mk.RegimeParams(P=self.P_.copy(), zero_prob=self.z_.copy(),
                               mean_volume=self.mean_volume.copy(),
                               vol_disp=np.sqrt(self.tau2_), spread=np.exp(self.a_ + self.b2_ / 2),
                               spread_disp=np.sqrt(self.b2_), sigma_bar=np.sqrt(self.s2_), price=price)


def select_k(obs, ks=(1, 2, 3, 4), seed=0):
    """BIC pour chaque nombre d'états ; renvoie (table, modèles)."""
    rows, models = [], {}
    for k in ks:
        m = ZeroInflatedHMM(n_states=k, seed=seed).fit(obs) if k > 1 else _one_state(obs)
        models[k] = m
        rows.append({"K": k, "loglik": m.loglik_, "n_params": m.n_params(), "BIC": m.bic(obs)})
    return rows, models


def _one_state(obs):
    m = ZeroInflatedHMM(n_states=1)
    feats = obs.features()
    m.pi0_, m.P_ = np.ones(1), np.ones((1, 1))
    m._m_step(feats, np.ones(obs.shape + (1,)), None)
    m.loglik_ = m.score(obs)
    m.n_obs_ = obs.volume.size
    m.n_params = lambda: 6
    return m
