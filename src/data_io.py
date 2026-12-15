"""Lecture de barres intrajournalières réelles (ou simulées) au format commun.

Format CSV attendu, une ligne par barre de 5 minutes :
    date, bar, mid, bid, ask, volume     (colonnes supplémentaires ignorées)
`bar` = indice 0..N-1 dans la séance continue (10h00-15h30). Les journées incomplètes
sont écartées. Ce module permet de remplacer la simulation par des données de la Bourse
de Casablanca (par ex. exportées d'un terminal ou du site de la Bourse) sans changer le
reste du pipeline.
"""
import numpy as np
import pandas as pd

from . import config as C
from .hmm import Observations

REQUIRED = ("date", "bar", "mid", "bid", "ask", "volume")


def load_bars(path_or_df, n_bars=C.N_BARS):
    df = pd.read_csv(path_or_df) if not isinstance(path_or_df, pd.DataFrame) else path_or_df.copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"colonnes manquantes : {missing}")
    if (df["ask"] < df["bid"]).any():
        raise ValueError("ask < bid sur certaines barres")
    if (df["volume"] < 0).any():
        raise ValueError("volume négatif")
    counts = df.groupby("date")["bar"].count()
    full = counts[counts == n_bars].index
    df = df[df["date"].isin(full)].sort_values(["date", "bar"])
    D = len(full)
    vol = df["volume"].to_numpy(float).reshape(D, n_bars)
    spread = (df["ask"] - df["bid"]).to_numpy(float).reshape(D, n_bars)
    mid = df["mid"].to_numpy(float).reshape(D, n_bars)
    ret = np.zeros_like(mid)
    ret[:, :-1] = np.diff(np.log(mid), axis=1)
    # dernière barre : rendement jusqu'à la clôture inconnu ici, mis à 0
    return Observations(volume=vol, spread=spread, ret=ret), df


def stylized_facts(df, n_bars=C.N_BARS):
    """Faits stylisés de liquidité d'un jeu de barres."""
    d = df.copy()
    d["spread_bps"] = 1e4 * (d["ask"] - d["bid"]) / d["mid"]
    daily = d.groupby("date").agg(volume=("volume", "sum"), mid=("mid", "mean"))
    return {
        "jours": int(len(daily)),
        "volume quotidien moyen (titres)": float(daily["volume"].mean()),
        "volume quotidien moyen (MAD)": float((daily["volume"] * daily["mid"]).mean()),
        "barres sans échange (%)": float(100 * (d["volume"] == 0).mean()),
        "fourchette médiane (bps)": float(d["spread_bps"].median()),
        "fourchette p90 (bps)": float(d["spread_bps"].quantile(0.9)),
        "jours avec ≥ 1 barre sans échange (%)": float(100 * d.groupby("date")["volume"].apply(lambda v: (v == 0).any()).mean()),
    }
