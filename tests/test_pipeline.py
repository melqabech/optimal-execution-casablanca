"""Tests unitaires : formules fermées, programmation dynamique, HMM, simulateur, backtest."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C
from src import market as mk
from src import hmm as H
from src import almgren_chriss as ac
from src import dp
from src import strategies as S
from src import backtest as B
from src import data_io


@pytest.fixture(scope="module")
def mid():
    prof = C.PROFILES["mid"]
    p = mk.true_params(prof)
    rng = np.random.default_rng(0)
    return prof, p, mk.simulate(p, 80, rng), mk.simulate(p, 60, rng)


def test_closed_form_equals_riccati():
    for q in (1e-4, 1e-2, 0.5):
        assert np.allclose(ac.trajectory(1000, 30, 1.0, q), ac.riccati_trajectory(1000, 30, 1.0, q))


def test_closed_form_satisfies_euler_lagrange():
    eta, q = 2.0, 0.03
    x = ac.trajectory(500, 25, eta, q)
    lhs = x[:-2] - 2 * x[1:-1] + x[2:]
    assert np.allclose(lhs, q / eta * x[1:-1], atol=1e-9)


def test_twap_limit_when_risk_neutral():
    assert np.allclose(ac.trajectory(100, 10, 1.0, 0.0), np.linspace(100, 0, 11))


def test_dp_recovers_almgren_chriss(mid):
    """Un régime, sans fourchette ni contrainte de volume : la DP retrouve la formule fermée."""
    prof, p, *_ = mid
    p1 = mk.RegimeParams(P=np.ones((1, 1)), zero_prob=np.zeros(1), mean_volume=p.mean_volume[1:2],
                         vol_disp=np.ones(1), spread=p.spread[1:2], spread_disp=np.ones(1),
                         sigma_bar=p.sigma_bar[1:2], price=p.price)
    X, N = 1500.0, 20
    lam = dp.risk_aversion(p1, 3.0, n_bars=N, ref_state=0)
    pol = dp.solve(p1, X, lam, n_bars=N, G=401, unconstrained=True, half_spread=False, block_discount=1e3)
    x, traj = np.array([X]), [X]
    for t in range(N):
        x = x - pol.order(t, x, np.ones((1, 1)))
        traj.append(x[0])
    cf = ac.trajectory(X, N, p1.impact(1.0)[0], lam * (p.price * p.sigma_bar[1]) ** 2)
    assert np.abs(np.array(traj) - cf).max() < 0.02 * X


def test_dp_trades_more_in_liquid_regime(mid):
    prof, p, *_ = mid
    X = 0.1 * prof.adv_shares
    pol = dp.solve(p, X, dp.risk_aversion(p, 2.0), n_bars=C.N_BARS, G=81)
    x = np.array([X])
    n = [pol.order(10, x, np.eye(3)[[k]])[0] for k in range(3)]
    assert n[0] > n[1] > n[2]


def test_simulator_respects_tick_and_zeros(mid):
    prof, p, tr, _ = mid
    tick = float(mk.tick_size(p.price))
    assert np.allclose(np.round(tr.spread / tick), tr.spread / tick)
    assert (tr.spread >= tick - 1e-12).all()
    for k in range(3):
        share = (tr.volume[tr.regime == k] == 0).mean()
        assert abs(share - p.zero_prob[k]) < 0.06


def test_hmm_em_monotone_and_recovers(mid):
    prof, p, tr, te = mid
    m = H.ZeroInflatedHMM(3, n_restarts=1).fit(H.Observations.from_paths(tr))
    assert np.all(np.diff(m.history_) > -1e-6 * abs(m.history_[-1]))
    assert np.allclose(m.z_, p.zero_prob, atol=0.05)
    filt, pred = m.filter(H.Observations.from_paths(te))
    assert np.allclose(filt.sum(-1), 1) and np.allclose(pred.sum(-1), 1)
    assert (filt.argmax(2) == te.regime).mean() > 0.75


def test_predictive_belief_has_no_lookahead(mid):
    """Modifier l'observation de la barre t ne change pas la croyance prédictive en t."""
    prof, p, tr, te = mid
    m = H.ZeroInflatedHMM(3, n_restarts=1).fit(H.Observations.from_paths(tr))
    o = H.Observations.from_paths(te)
    _, pred = m.filter(o)
    vol = o.volume.copy()
    vol[:, 30] = vol[:, 30] * 10 + 100
    _, pred2 = m.filter(H.Observations(vol, o.spread, o.ret))
    assert np.allclose(pred[:, :31], pred2[:, :31])
    assert not np.allclose(pred[:, 31], pred2[:, 31])


def test_backtest_accounting(mid):
    prof, p, _, te = mid
    X = 0.05 * prof.adv_shares
    r = B.run(S.twap(X, C.N_BARS), te, p, X, block_discount=prof.block_discount)
    assert np.all(r["residual_pct"] >= 0) and np.all(r["residual_pct"] <= 100)
    # sans impact ni fourchette, sur un prix constant, le coût est nul si tout est exécuté
    flat = mk.MarketPaths(regime=np.ones((5, C.N_BARS), int), volume=np.full((5, C.N_BARS), 1e9),
                          spread=np.full((5, C.N_BARS), 1e-12), ret=np.zeros((5, C.N_BARS)), price0=100.0)
    r = B.run(S.twap(1000, C.N_BARS), flat, p, 1000, theta=0.0, perm_ratio=0.0)
    assert np.allclose(r["IS_bps"], 0, atol=1e-6) and np.allclose(r["residual_pct"], 0)


def test_data_io_roundtrip(mid):
    prof, p, tr, _ = mid
    df = mk.to_frame(tr)
    obs, clean = data_io.load_bars(df)
    assert obs.volume.shape == tr.volume.shape
    assert np.allclose(obs.volume, tr.volume)
    with pytest.raises(ValueError):
        data_io.load_bars(df.drop(columns=["ask"]))


def test_dp_recovers_regime_switching_riccati(mid):
    """Trois régimes observés, sans fourchette ni contrainte : DP = récurrence de Riccati à régimes."""
    prof, p, tr, _ = mid
    N, X = 20, 1500.0
    lam = dp.risk_aversion(p, 3.0, n_bars=N)
    pol = dp.solve(p, X, lam, n_bars=N, G=401, unconstrained=True, half_spread=False, block_discount=1e3)
    regs = tr.regime[0, :N]
    x, traj = np.array([X]), [X]
    for t in range(N):
        x = x - pol.order(t, x, np.eye(3)[[regs[t]]])
        traj.append(x[0])
    ref, _ = ac.regime_riccati(X, N, p.impact(1.0), lam * (p.price * p.sigma_bar) ** 2, p.P, regs)
    assert np.abs(np.array(traj) - ref).max() < 0.02 * X
