"""Génère les tableaux du rapport à partir de reports/tables/*.csv puis compile rapport.typ en PDF.

Usage : python reports/build_report.py   (après run_pipeline.py)
"""
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent
T = R / "tables"
PROF = {"large": "Grande cap.", "mid": "Cap. moyenne", "small": "Petite cap."}


def fr(x, d=1):
    if isinstance(x, str):
        return x
    if pd.isna(x):
        return "–"
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def typ_table(df, name, digits=1, align=None, bold_rows=()):
    cols = list(df.columns)
    al = align or ("left",) + ("right",) * (len(cols) - 1)
    out = [f"#let {name} = table(columns: {len(cols)}, align: ({', '.join(al)}),",
           "  stroke: none, inset: (x: 5pt, y: 3.2pt),",
           "  table.hline(stroke: 0.8pt),",
           "  " + ", ".join(f"[*{c}*]" for c in cols) + ",",
           "  table.hline(stroke: 0.5pt),"]
    for i, (_, r) in enumerate(df.iterrows()):
        cells = [fr(v, digits) for v in r.values]
        if i in bold_rows:
            cells = [f"*{c}*" for c in cells]
        out.append("  " + ", ".join(f"[{c}]" for c in cells) + ",")
    out.append("  table.hline(stroke: 0.8pt),\n)")
    return "\n".join(out)


parts = []
f = pd.read_csv(T / "01_faits_stylises.csv")
f = pd.DataFrame({"Profil": [PROF[k] for k in ("large", "mid", "small")], "Cours (MAD)": f["cours (MAD)"],
                  "ADV (M MAD)": f["volume quotidien moyen (MAD)"] / 1e6,
                  "Barres vides (%)": f["barres sans échange (%)"],
                  "Fourchette méd. (bps)": f["fourchette médiane (bps)"],
                  "Fourchette p90 (bps)": f["fourchette p90 (bps)"],
                  "Régimes L/N/S (%)": f["part régime Liquide/Normal/Sec (%)"]})
parts.append(typ_table(f, "tab_faits"))

a = pd.read_csv(T / "04_precision_regimes.csv")
a.insert(0, "Profil", a.pop("profil").map(PROF))
a.columns = ["Profil", "Filtré", "Prédictif", "Lissé", "Viterbi", "Gaussien (Viterbi)"]
a.iloc[:, 1:] = a.iloc[:, 1:] * 100
parts.append(typ_table(a, "tab_precision"))

p = pd.read_csv(T / "03_parametres_hmm.csv")
p = p[p.profil == "mid"]
p = pd.DataFrame({"Régime": p["régime"],
                  "P_kk vrai / est.": [f"{fr(a_, 3)} / {fr(b, 3)}" for a_, b in zip(p["P_kk vrai"], p["P_kk estimé"])],
                  "z vrai / est.": [f"{fr(a_, 2)} / {fr(b, 2)}" for a_, b in zip(p["z vrai"], p["z estimé"])],
                  "volume vrai / est.": [f"{fr(a_, 0)} / {fr(b, 0)}" for a_, b in zip(p["volume moyen vrai"], p["volume moyen estimé"])],
                  "fourchette vraie / est. (MAD)": [f"{fr(a_, 2)} / {fr(b, 2)}" for a_, b in zip(p["fourchette vraie (MAD)"], p["fourchette estimée (MAD)"])],
                  "σ vraie / est. (bps)": [f"{fr(a_, 1)} / {fr(b, 1)}" for a_, b in zip(p["sigma vraie (bps/barre)"], p["sigma estimée (bps/barre)"])]})
parts.append(typ_table(p, "tab_params"))

b = pd.read_csv(T / "02_selection_bic.csv")
b = b.pivot(index="K", columns="profil", values="BIC").reset_index()[["K", "large", "mid", "small"]]
b.columns = ["K"] + [PROF[c] for c in ("large", "mid", "small")]
b["K"] = b["K"].astype(int).astype(str)
parts.append(typ_table(b, "tab_bic", digits=0))

bt = pd.read_csv(T / "05_backtest_principal.csv")
sel = bt[bt["taille (% ADV)"] == 10].copy()
for prof in ("large", "mid", "small"):
    s = sel[sel.profil == prof][["stratégie", "IS moyen (bps)", "IS écart-type (bps)", "CVaR 95 % (bps)",
                                 "fourchette (bps)", "impact (bps)", "décote blocs (bps)", "jours avec résidu (%)"]]
    s.columns = ["Stratégie", "IS moyen", "Écart-type", "CVaR 95 %", "Fourchette", "Impact", "Blocs", "Jours avec résidu (%)"]
    parts.append(typ_table(s.reset_index(drop=True), f"tab_bt_{prof}", bold_rows=(4,)))

v = pd.read_csv(T / "07_valeur_information.csv")
tt = pd.read_csv(T / "06_tests_apparies.csv")
tt = tt[tt.comparaison == "AC-HMM − AC illiquide"].reset_index(drop=True)
v = pd.DataFrame({"Profil": v.profil.map(PROF), "Taille (% ADV)": v["taille (% ADV)"].astype(int).astype(str),
                  "AC illiq. vs AC classique": v["gain AC illiquide vs AC classique (bps)"],
                  "AC-HMM vs AC illiq.": v["gain AC-HMM vs AC illiquide (bps)"],
                  "IC 95 %": [f"[{fr(-h, 1)} ; {fr(-l, 1)}]" for l, h in zip(tt.ic_bas, tt.ic_haut)],
                  "Oracle vs AC illiq.": v["gain Oracle vs AC illiquide (bps)"],
                  "Part captée (%)": v["part du gain oracle captée (%)"],
                  "AC-HMM vs TWAP (%)": v["gain AC-HMM vs TWAP (%)"]})
parts.append(typ_table(v, "tab_voi"))

rb = pd.read_csv(T / "09_robustesse.csv")
rb = pd.DataFrame({"Scénario": rb["scénario"], "TWAP": rb.TWAP, "AC illiquide": rb["AC illiquide"],
                   "AC-HMM": rb["AC-HMM"], "Oracle": rb.Oracle,
                   "Gain AC-HMM (IC 95 %)": [f"{fr(-d, 1)} [{fr(-h, 1)} ; {fr(-l, 1)}]" for d, l, h in
                                             zip(rb["AC-HMM − AC illiquide"], rb["IC bas"], rb["IC haut"])]})
parts.append(typ_table(rb, "tab_rob"))

(R / "_tables.typ").write_text("\n\n".join(parts) + "\n", encoding="utf-8")

import typst
typst.compile(str(R / "rapport.typ"), output=str(R / "rapport_execution_optimale.pdf"), root=str(R))
print("PDF :", R / "rapport_execution_optimale.pdf")
