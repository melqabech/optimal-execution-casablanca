"""Pipeline complet : exécution optimale sur un marché peu liquide (Bourse de Casablanca).

Usage :  python run_pipeline.py           (≈ 6-8 min sur 4 cœurs)
         python run_pipeline.py --fast    (300 journées de test, pour vérifier)
Produit : data/simulated/, reports/figures/, reports/tables/, reports/results.json
"""
import json
import sys
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src import market as mk
from src import hmm as H
from src import almgren_chriss as ac
from src import dp
from src import strategies as S
from src import backtest as B
from src import data_io
from src.plots import setup, save, shade_regimes

warnings.filterwarnings("ignore")
setup()
FAST = "--fast" in sys.argv
N_TEST = 300 if FAST else C.N_TEST_DAYS
RESULTS = {"n_test_days": N_TEST, "fast": FAST}
T0 = time.time()
N = C.N_BARS


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def table(df, name):
    df.to_csv(C.TABLE_DIR / f"{name}.csv", index=False, float_format="%.6g")
    return df


def seed(*keys):
    return np.random.default_rng([C.SEED, *keys])


# =============================================================== 1. Données
def build_data():
    data, facts = {}, []
    for i, (name, prof) in enumerate(C.PROFILES.items()):
        p = mk.true_params(prof)
        train = mk.simulate(p, C.N_TRAIN_DAYS, seed(1, i))
        test = mk.simulate(p, N_TEST, seed(2, i))
        df = mk.to_frame(train)
        df.to_csv(C.SIM_DIR / f"{name}_train.csv", index=False)
        f = data_io.stylized_facts(df)
        facts.append({"profil": prof.label, "cours (MAD)": prof.price, **f,
                      "part régime Liquide/Normal/Sec (%)": "/".join(
                          f"{100 * (train.regime == k).mean():.0f}" for k in range(3))})
        data[name] = {"prof": prof, "p": p, "train": train, "test": test}
    table(pd.DataFrame(facts), "01_faits_stylises")
    RESULTS["faits_stylises"] = facts

    # Figure 1 : une journée type (capitalisation moyenne)
    d = data["mid"]["test"]
    day = int(np.argmax([len(np.unique(r)) + 0.01 * (r == 2).sum() for r in d.regime[:200]]))
    reg = d.regime[day]
    mid = d.mid_path()[day, :N]
    fig, axs = plt.subplots(3, 1, figsize=(9, 6.4), sharex=True)
    for ax in axs:
        shade_regimes(ax, reg)
    axs[0].bar(np.arange(N), d.volume[day], width=0.8, color="#257de0")
    axs[0].set_ylabel("volume (titres)")
    axs[0].set_title("Une journée simulée, capitalisation moyenne (fond : régime vrai)")
    axs[1].step(np.arange(N), 1e4 * d.spread[day] / mid, where="mid", color="#191919", lw=1.6)
    axs[1].set_ylabel("fourchette (bps)")
    axs[2].plot(np.arange(N), mid, color="#191919", lw=1.6)
    axs[2].set_ylabel("mid (MAD)")
    axs[2].set_xlabel("barre de 5 min (10h00 → 15h30)")
    from matplotlib.patches import Patch
    axs[0].legend([Patch(color=c) for c in C.REGIME_SHADES], C.REGIMES, ncol=3, loc="upper right")
    save(fig, "01_journee_type")

    # Figure 2 : pourquoi des émissions zéro-inflatées
    tr = data["mid"]["train"]
    u = mk.intraday_profile()
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4))
    zero_share = [100 * (tr.volume[tr.regime == k] == 0).mean() for k in range(3)]
    axs[0].bar(C.REGIMES, zero_share, color="#257de0", width=0.55)
    for k, z in enumerate(zero_share):
        axs[0].text(k, z + 1.5, f"{z:.0f} %", ha="center", color="#191919")
    axs[0].set_ylabel("barres sans échange (%)")
    axs[0].set_title("Masse en zéro par régime")
    lv = np.log1p(tr.volume / u[None, :])
    axs[1].hist(lv.ravel(), bins=60, color="#257de0", edgecolor="white", linewidth=0.5)
    axs[1].set_xlabel("log(1 + volume désaisonnalisé)")
    axs[1].set_title("log(1+V) : pic en 0, loi non gaussienne")
    save(fig, "02_masse_en_zero")
    log("données simulées et faits stylisés")
    return data


# =============================================================== 2. HMM
def fit_hmms(data):
    from hmmlearn.hmm import GaussianHMM
    bic_rows, par_rows, acc_rows = [], [], []
    for name, d in data.items():
        otr, ote = H.Observations.from_paths(d["train"]), H.Observations.from_paths(d["test"])
        rows, models = H.select_k(otr, ks=(1, 2, 3, 4))
        for r in rows:
            bic_rows.append({"profil": name, **r})
        m3, m1 = models[3], models[1]
        d.update(m3=m3, m1=m1, m2=models[2], ote=ote)
        p = d["p"]
        est = m3.to_regime_params(p.price)
        for k in range(3):
            par_rows.append({"profil": name, "régime": C.REGIMES[k],
                             "P_kk vrai": p.P[k, k], "P_kk estimé": m3.P_[k, k],
                             "z vrai": p.zero_prob[k], "z estimé": m3.z_[k],
                             "volume moyen vrai": p.mean_volume[k], "volume moyen estimé": est.mean_volume[k],
                             "fourchette vraie (MAD)": p.spread[k], "fourchette estimée (MAD)": est.spread[k],
                             "sigma vraie (bps/barre)": 1e4 * p.sigma_bar[k],
                             "sigma estimée (bps/barre)": 1e4 * est.sigma_bar[k]})
        filt, pred = m3.filter(ote)
        d["pred"] = pred
        truth = d["test"].regime
        acc = lambda q: float((q == truth).mean())
        # référence : HMM gaussien (hmmlearn) sur log(1+V), log s, |r|
        u = mk.intraday_profile()
        def gfeat(o):
            return np.stack([np.log1p(o.volume / u[None, :]), np.log(o.spread), np.abs(o.ret)], -1)
        Xtr, Xte = gfeat(otr), gfeat(ote)
        g = GaussianHMM(3, covariance_type="diag", n_iter=200, random_state=0)
        g.fit(Xtr.reshape(-1, 3), lengths=[N] * Xtr.shape[0])
        raw = g.predict(Xte.reshape(-1, 3), lengths=[N] * Xte.shape[0]).reshape(truth.shape)
        # étiquetage le plus favorable au modèle gaussien (meilleure permutation des états)
        from itertools import permutations
        gv = max((np.array(pm)[raw] for pm in permutations(range(3))), key=lambda q: (q == truth).mean())
        acc_rows.append({"profil": name,
                         "ZI-HMM filtré P(R_t|F_t)": acc(filt.argmax(2)),
                         "ZI-HMM prédictif P(R_t|F_t-1)": acc(pred.argmax(2)),
                         "ZI-HMM lissé": acc(m3.smooth(ote).argmax(2)),
                         "ZI-HMM Viterbi": acc(m3.viterbi(ote)),
                         "HMM gaussien Viterbi (hmmlearn, meilleure permutation)": acc(gv)})
        conf = pd.crosstab(pd.Series(truth.ravel(), name="vrai"), pd.Series(pred.argmax(2).ravel(), name="prédit"),
                           normalize="index")
        conf.index = [C.REGIMES[i] for i in conf.index]
        conf.columns = [C.REGIMES[i] for i in conf.columns]
        conf.reset_index(names="vrai \\ prédit").to_csv(C.TABLE_DIR / f"04_confusion_predictive_{name}.csv",
                                                       index=False, float_format="%.3f")
    bic = table(pd.DataFrame(bic_rows), "02_selection_bic")
    table(pd.DataFrame(par_rows), "03_parametres_hmm")
    acc = table(pd.DataFrame(acc_rows), "04_precision_regimes")
    RESULTS["bic_best_K"] = {n: int(g.loc[g.BIC.idxmin(), "K"]) for n, g in bic.groupby("profil")}
    RESULTS["precision_regimes"] = acc.to_dict("records")

    fig, axs = plt.subplots(1, 3, figsize=(10, 3.0))
    for ax, (name, g) in zip(axs, bic.groupby("profil", sort=False)):
        ax.plot(g.K, g.BIC, "o-", color="#257de0", ms=7)
        kb = g.loc[g.BIC.idxmin(), "K"]
        ax.plot([kb], [g.BIC.min()], "o", color="#191919", ms=9, mfc="none", mew=2)
        ax.set_title(C.PROFILES[name].label.split(" (")[0])
        ax.set_xlabel("nombre d'états K")
        ax.set_xticks([1, 2, 3, 4])
    axs[0].set_ylabel("BIC")
    fig.suptitle("Sélection du nombre de régimes (cercle : minimum du BIC)", fontsize=11, fontweight="bold", y=1.03)
    save(fig, "03_bic")

    d = data["mid"]
    day = 3
    fig, ax = plt.subplots(figsize=(9, 3.2))
    shade_regimes(ax, d["test"].regime[day])
    pr = d["pred"][day]
    ax.plot(pr[:, 0], color="#257de0", label="P(Liquide)")
    ax.plot(pr[:, 2], color="#f47230", label="P(Sec)")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("barre de 5 min")
    ax.set_ylabel("croyance prédictive")
    ax.set_title("Filtre HMM en ligne (sans regard vers le futur) ; fond = régime vrai")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.22))
    save(fig, "04_filtre_hmm")
    log("HMM : BIC, paramètres, précision")


# =============================================================== 3. Almgren-Chriss et politique
def theory_figures(data):
    d = data["mid"]
    p, prof = d["p"], d["prof"]
    X = 0.10 * prof.adv_shares
    eta, sig = p.impact(1.0)[1], p.price * p.sigma_bar[1]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    blues = ["#bcd6f5", "#8bb9ee", "#5a9be6", "#257de0", "#1a5fae", "#10407a"]
    for c, kT in zip(blues, C.FRONTIER_KT):
        x = ac.trajectory(X, N, eta, ac.q_from_kappa(kT / N, eta))
        axs[0].plot(np.arange(N + 1), x / X * 100, color=c, label=f"κT = {kT:g}")
    axs[0].set_xlabel("barre")
    axs[0].set_ylabel("inventaire restant (%)")
    axs[0].set_title("Trajectoires d'Almgren-Chriss")
    axs[0].legend(fontsize=8)
    fr = pd.DataFrame(ac.efficient_frontier(X, N, eta, sig, np.linspace(0.02, 12, 80) / N, half_spread=p.spread[1] / 2))
    notional = X * p.price
    axs[1].plot(1e4 * fr["std"] / notional, 1e4 * fr["E"] / notional, color="#257de0")
    for kT in C.FRONTIER_KT[2:]:
        r = ac.efficient_frontier(X, N, eta, sig, [kT / N], half_spread=p.spread[1] / 2)[0]
        axs[1].plot(1e4 * r["std"] / notional, 1e4 * r["E"] / notional, "o", color="#191919", ms=5)
        axs[1].annotate(f"{kT:g}", (1e4 * r["std"] / notional, 1e4 * r["E"] / notional), textcoords="offset points",
                        xytext=(5, 3), fontsize=8, color="#666666")
    axs[1].set_xlabel("écart-type du coût (bps)")
    axs[1].set_ylabel("coût espéré (bps)")
    axs[1].set_title("Frontière efficiente (régime Normal, sans contrainte)")
    save(fig, "05_almgren_chriss")

    lam = dp.risk_aversion(p, C.URGENCY_KT)
    pol = dp.solve(p, X, lam, block_discount=prof.block_discount)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    reg_col = ["#257de0", "#666666", "#f47230"]
    for ax, t in zip(axs, (5, 33, 60)):
        for k in range(3):
            n = pol.order(t, pol.grid, np.tile(np.eye(3)[k], (len(pol.grid), 1)))
            ax.plot(pol.grid / X * 100, n / X * 100, color=reg_col[k], label=C.REGIMES[k])
        ax.set_title(f"barre {t}")
        ax.set_xlabel("inventaire restant (% de X)")
    axs[0].set_ylabel("ordre envoyé (% de X)")
    axs[0].legend()
    fig.suptitle("Politique optimale par régime (capitalisation moyenne, X = 10 % ADV)",
                 fontsize=11, fontweight="bold", y=1.03)
    save(fig, "06_politique_dp")
    log("figures théoriques")


# =============================================================== 4. Backtest
def make_strategies(d, X, lam, rho=C.PARTICIPATION_CAP, theta=1.0, m3=None):
    prof = d["prof"]
    m3 = d["m3"] if m3 is None else m3
    p1 = d["m1"].to_regime_params(prof.price)
    p3 = m3.to_regime_params(prof.price)
    kw = dict(block_discount=prof.block_discount, rho=rho, theta=theta)
    return [S.twap(X, N), S.vwap(X, N), S.ac_classic(X, N, p1, lam, theta),
            S.DPStrategy("AC illiquide", dp.solve(p1, X, lam, **kw), "none"),
            S.DPStrategy("AC-HMM", dp.solve(p3, X, lam, **kw), "belief"),
            S.DPStrategy("Oracle", dp.solve(d["p"], X, lam, **kw), "oracle")]


def run_all(strats, d, X, pred=None, paths=None, true_p=None, rho=C.PARTICIPATION_CAP, theta=1.0, record=False):
    paths = d["test"] if paths is None else paths
    true_p = d["p"] if true_p is None else true_p
    ctx = {"belief": d["pred"] if pred is None else pred}
    return {s.name: B.run(s, paths, true_p, X, ctx=dict(ctx), rho=rho, theta=theta,
                          perm_ratio=d["prof"].perm_ratio, block_discount=d["prof"].block_discount,
                          record=record) for s in strats}


def backtest(data):
    rows, tests, voi = [], [], []
    store = {}
    for name, d in data.items():
        prof = d["prof"]
        lam = dp.risk_aversion(d["p"], C.URGENCY_KT)
        d["lam"] = lam
        for pct in C.ORDER_SIZES_PCT_ADV:
            X = pct * prof.adv_shares
            res = run_all(make_strategies(d, X, lam), d, X, record=(name == "mid" and pct == 0.10))
            store[(name, pct)] = res
            for s, r in res.items():
                rows.append({"profil": name, "taille (% ADV)": 100 * pct, **B.summarize(s, r)})
            for other in ("TWAP", "AC classique", "AC illiquide", "Oracle"):
                tests.append({"profil": name, "taille (% ADV)": 100 * pct, "comparaison": f"AC-HMM − {other}",
                              **B.paired_test(res["AC-HMM"]["IS_bps"], res[other]["IS_bps"])})
            m = {s: r["IS_bps"].mean() for s, r in res.items()}
            voi.append({"profil": name, "taille (% ADV)": 100 * pct,
                        "gain AC illiquide vs AC classique (bps)": m["AC classique"] - m["AC illiquide"],
                        "gain AC-HMM vs AC illiquide (bps)": m["AC illiquide"] - m["AC-HMM"],
                        "gain Oracle vs AC illiquide (bps)": m["AC illiquide"] - m["Oracle"],
                        "part du gain oracle captée (%)": (100 * (m["AC illiquide"] - m["AC-HMM"]) /
                                                           (m["AC illiquide"] - m["Oracle"])
                                                           if m["AC illiquide"] - m["Oracle"] > 2 else np.nan),
                        "gain AC-HMM vs TWAP (%)": 100 * (m["TWAP"] - m["AC-HMM"]) / m["TWAP"]})
        log(f"backtest {name}")
    main = table(pd.DataFrame(rows), "05_backtest_principal")
    tst = table(pd.DataFrame(tests), "06_tests_apparies")
    v = table(pd.DataFrame(voi), "07_valeur_information")
    RESULTS["backtest"] = main.to_dict("records")
    RESULTS["valeur_information"] = v.to_dict("records")
    RESULTS["tests_apparies"] = tst.to_dict("records")

    # Figure 7 : coût moyen par stratégie (10 % ADV), un panneau par profil
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.6))
    for ax, name in zip(axs, C.PROFILES):
        res = store[(name, 0.10)]
        means = np.array([res[s]["IS_bps"].mean() for s in C.STRATEGIES])
        ax.bar(range(6), means, color=[C.COLORS[s] for s in C.STRATEGIES], width=0.72,
               edgecolor="white", linewidth=2)
        ax.set_xticks(range(6))
        ax.set_xticklabels(C.STRATEGIES, rotation=40, ha="right", fontsize=8)
        ax.set_title(C.PROFILES[name].label.split(" (")[0])
        lo, hi = means.min() * 0.85, means.max() * 1.08
        ax.set_ylim(lo, hi)
        for i, mval in enumerate(means):
            ax.text(i, mval + (hi - lo) * 0.015, f"{mval:.1f}", ha="center", fontsize=8, color="#191919")
    axs[0].set_ylabel("implementation shortfall moyen (bps)")
    fig.suptitle(f"Coût moyen d'un ordre de 10 % de l'ADV ({N_TEST} journées simulées ; axe tronqué,"
                 " écarts testés par différences appariées)",
                 fontsize=11, fontweight="bold", y=1.03)
    save(fig, "07_backtest_cout_moyen")

    # Figure 8 : décomposition du coût (capitalisation moyenne, 10 % ADV)
    res = store[("mid", 0.10)]
    comp = ["spread_bps", "impact_bps", "block_bps"]
    lab = ["demi-fourchette", "impact temporaire", "décote marché de blocs"]
    cols = ["#257de0", "#f47230", "#00b894"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    left = np.zeros(6)
    for c, l, col in zip(comp, lab, cols):
        vals = np.array([res[s][c].mean() for s in C.STRATEGIES])
        ax.barh(range(6), vals, left=left, color=col, label=l, edgecolor="white", linewidth=2, height=0.65)
        left += vals
    ax.set_yticks(range(6))
    ax.set_yticklabels(C.STRATEGIES)
    ax.invert_yaxis()
    ax.set_xlabel("coût moyen hors risque de prix (bps)")
    ax.set_title("Décomposition du coût, capitalisation moyenne, 10 % de l'ADV")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    save(fig, "08_decomposition_cout")

    # Figure 9 : trajectoires sur une journée
    d = data["mid"]
    day = int(np.argmax([(r[:30] == 0).sum() + (r[30:] == 2).sum() for r in d["test"].regime[:300]]))
    fig, axs = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    shade_regimes(axs[0], d["test"].regime[day])
    shade_regimes(axs[1], d["test"].regime[day])
    X = 0.10 * d["prof"].adv_shares
    for s in ("TWAP", "AC classique", "AC illiquide", "AC-HMM", "Oracle"):
        axs[0].step(np.arange(N + 1), 100 * res[s]["traj"][day] / X, where="post", color=C.COLORS[s], label=s,
                    lw=2.4 if s == "AC-HMM" else 1.6)
    axs[0].set_ylabel("inventaire restant (%)")
    axs[0].set_title("Une journée : l'AC-HMM vend dans les phases liquides et attend dans les phases sèches")
    axs[0].legend(fontsize=8, loc="upper right")
    axs[1].plot(d["pred"][day, :, 0], color="#257de0", lw=1.5, label="P(Liquide)")
    axs[1].plot(d["pred"][day, :, 2], color="#f47230", lw=1.5, label="P(Sec)")
    axs[1].set_ylabel("croyance")
    axs[1].set_xlabel("barre de 5 min")
    axs[1].legend(fontsize=8, ncol=2, loc="upper right")
    save(fig, "09_trajectoires_journee")
    return store


# =============================================================== 5. Frontière simulée
def frontier(data):
    d = data["mid"]
    prof = d["prof"]
    X = 0.10 * prof.adv_shares
    rows = []
    p1, p3 = d["m1"].to_regime_params(prof.price), d["m3"].to_regime_params(prof.price)
    for kT in C.FRONTIER_KT:
        lam = dp.risk_aversion(d["p"], kT)
        kw = dict(block_discount=prof.block_discount)
        strats = [S.ac_classic(X, N, p1, lam, 1.0),
                  S.DPStrategy("AC illiquide", dp.solve(p1, X, lam, **kw), "none"),
                  S.DPStrategy("AC-HMM", dp.solve(p3, X, lam, **kw), "belief")]
        res = run_all(strats, d, X)
        for s, r in res.items():
            rows.append({"kappaT": kT, "stratégie": s, "IS moyen": r["IS_bps"].mean(), "IS écart-type": r["IS_bps"].std()})
    for s in (S.twap(X, N), S.vwap(X, N)):
        r = run_all([s], d, X)[s.name]
        rows.append({"kappaT": np.nan, "stratégie": s.name, "IS moyen": r["IS_bps"].mean(), "IS écart-type": r["IS_bps"].std()})
    fr = table(pd.DataFrame(rows), "08_frontiere_simulee")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for s in ("AC classique", "AC illiquide", "AC-HMM"):
        g = fr[fr["stratégie"] == s]
        ax.plot(g["IS écart-type"], g["IS moyen"], "o-", color=C.COLORS[s], label=s, ms=6)
        if s == "AC-HMM":
            for _, r in g[g.kappaT.isin([0.25, 2.0, 8.0])].iterrows():
                ax.annotate(f"κT={r.kappaT:g}", (r["IS écart-type"], r["IS moyen"]), textcoords="offset points",
                            xytext=(6, -10), fontsize=7.5, color="#666666")
    for s in ("TWAP", "VWAP"):
        g = fr[fr["stratégie"] == s]
        ax.plot(g["IS écart-type"], g["IS moyen"], "D", color=C.COLORS[s], label=s, ms=8)
    ax.set_xlabel("écart-type de l'implementation shortfall (bps)")
    ax.set_ylabel("IS moyen (bps)")
    ax.set_title("Frontières coût-risque simulées (capitalisation moyenne, 10 % ADV)")
    ax.legend(fontsize=8)
    save(fig, "10_frontiere_simulee")
    RESULTS["frontiere"] = fr.to_dict("records")
    log("frontière simulée")


# =============================================================== 6. Robustesse
def robustness(data):
    d = data["mid"]
    prof, p = d["prof"], d["p"]
    X = 0.10 * prof.adv_shares
    lam = d["lam"]
    rows = []
    focus = ("TWAP", "AC illiquide", "AC-HMM", "Oracle")

    def record(label, res):
        t = B.paired_test(res["AC-HMM"]["IS_bps"], res["AC illiquide"]["IS_bps"])
        rows.append({"scénario": label, **{s: res[s]["IS_bps"].mean() for s in focus},
                     "AC-HMM − AC illiquide": t["diff"], "IC bas": t["ic_bas"], "IC haut": t["ic_haut"]})

    def only(strats):
        return [s for s in strats if s.name in focus]

    record("Référence", run_all(only(make_strategies(d, X, lam)), d, X))

    # (a) HMM à 2 états au lieu de 3
    _, pred2 = d["m2"].filter(d["ote"])
    record("HMM à 2 états", run_all(only(make_strategies(d, X, lam, m3=d["m2"])), d, X, pred=pred2))

    # (b) marché mal spécifié : queues épaisses, bruits autocorrélés (entraînement et test)
    tr = mk.simulate(p, C.N_TRAIN_DAYS, seed(5, 1), misspecified=True)
    te = mk.simulate(p, N_TEST, seed(5, 2), misspecified=True)
    otr, ote = H.Observations.from_paths(tr), H.Observations.from_paths(te)
    dd = dict(d, m3=H.ZeroInflatedHMM(3).fit(otr), m1=H._one_state(otr), test=te)
    dd["pred"] = dd["m3"].filter(ote)[1]
    record("Marché mal spécifié (Student, AR(1))", run_all(only(make_strategies(dd, X, lam)), dd, X))

    # (c) dérive des régimes après l'estimation (écarts entre régimes plus marqués / atténués)
    for drift in (1.3, 0.7):
        pt = mk.true_params(prof, drift=drift)
        te = mk.simulate(pt, N_TEST, seed(6, int(drift * 10)))
        ote = H.Observations.from_paths(te)
        dd = dict(d, test=te, p=pt, pred=d["m3"].filter(ote)[1])
        strats = make_strategies(dict(d, p=pt), X, lam)
        record(f"Dérive des régimes ×{drift} (HMM non réestimé)", run_all(only(strats), dd, X, true_p=pt))

    # (d) historique court
    tr = mk.simulate(p, 20, seed(7, 1))
    otr = H.Observations.from_paths(tr)
    dd = dict(d, m3=H.ZeroInflatedHMM(3).fit(otr), m1=H._one_state(otr))
    dd["pred"] = dd["m3"].filter(d["ote"])[1]
    record("Historique de 20 jours seulement", run_all(only(make_strategies(dd, X, lam)), dd, X))

    # (e) contrainte de participation
    for rho in (0.10, 0.30):
        record(f"Participation max {int(rho * 100)} %",
               run_all(only(make_strategies(d, X, lam, rho=rho)), d, X, rho=rho))

    # (f) impact sous-estimé : vrai theta = 1,5, modèle theta = 1
    strats = only(make_strategies(d, X, lam, theta=1.0))
    record("Impact réel 50 % plus fort que prévu", run_all(strats, d, X, theta=1.5))

    rb = table(pd.DataFrame(rows), "09_robustesse")
    RESULTS["robustesse"] = rb.to_dict("records")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(rb))[::-1]
    ax.errorbar(-rb["AC-HMM − AC illiquide"], y, xerr=[rb["IC haut"] - rb["AC-HMM − AC illiquide"],
                rb["AC-HMM − AC illiquide"] - rb["IC bas"]], fmt="o", color="#257de0", ms=7, capsize=3, lw=1.5)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(rb["scénario"])
    ax.set_xlabel("gain de l'AC-HMM sur l'AC illiquide (bps, IC 95 %)")
    ax.set_title("Robustesse (capitalisation moyenne, 10 % ADV)")
    save(fig, "11_robustesse")
    log("robustesse")


def main():
    data = build_data()
    fit_hmms(data)
    theory_figures(data)
    backtest(data)
    frontier(data)
    robustness(data)
    RESULTS["duree_s"] = round(time.time() - T0)
    with open(C.REPORT_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1, default=float)
    log("terminé")


if __name__ == "__main__":
    main()
