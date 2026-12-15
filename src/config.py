"""Chemins, graines et hypothèses de calibration.

Toutes les hypothèses chiffrées du projet sont regroupées ici. Les ordres de grandeur
proviennent de sources publiques (voir data/calibration/faits_stylises.md) ; ce ne sont
PAS des estimations sur données réelles de carnet d'ordres.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SIM_DIR = DATA_DIR / "simulated"
RAW_DIR = DATA_DIR / "raw"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
TABLE_DIR = REPORT_DIR / "tables"
for _d in (SIM_DIR, RAW_DIR, FIG_DIR, TABLE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 2027

# ------------------------------------------------------------------ séance
SESSION_START = "10:00"           # cotation en continu 10h00 - 15h30 (AMMC)
SESSION_MINUTES = 330
BAR_MINUTES = 5
N_BARS = SESSION_MINUTES // BAR_MINUTES   # 66 barres de 5 minutes
PRICE_LIMIT = 0.06                # seuil de variation ±6 % / clôture veille (AMMC)

# ------------------------------------------------------------------ régimes
REGIMES = ("Liquide", "Normal", "Sec")
# Matrice de transition par barre de 5 min (durées moyennes ≈ 25, 25 et 20 barres)
TRANSITION = np.array([[0.960, 0.030, 0.010],
                       [0.020, 0.960, 0.020],
                       [0.010, 0.040, 0.950]])
VOLUME_MULT = np.array([2.0, 1.0, 0.30])    # volume moyen relatif au régime Normal
SPREAD_MULT = np.array([0.75, 1.0, 1.6])     # fourchette relative
SIGMA_MULT = np.array([0.8, 1.0, 1.4])      # volatilité relative
VOLUME_DISPERSION = 1.0                     # écart-type du log-volume (barres non nulles)
SPREAD_DISPERSION = 0.35                    # écart-type du log-spread


@dataclass(frozen=True)
class StockProfile:
    """Profil stylisé d'une valeur de la cote (pas une valeur réelle)."""
    name: str
    label: str
    price: float          # cours de référence (MAD)
    adv_shares: float     # volume quotidien moyen en régime Normal (titres)
    spread_bps: float     # fourchette moyenne en régime Normal (points de base)
    sigma_daily: float    # volatilité quotidienne en régime Normal
    zero_prob: tuple      # probabilité d'une barre sans transaction, par régime
    block_discount: float # décote d'une cession résiduelle sur le marché de blocs
    impact_theta: float = 1.0  # vendre 1 volume moyen de barre coûte theta × spread en plus
    perm_ratio: float = 0.2    # impact permanent gamma = perm_ratio × eta (régime Normal)

    @property
    def adv_mad(self):
        return self.adv_shares * self.price


PROFILES = {
    "large": StockProfile("large", "Grande capitalisation (type MASI 20)", price=520.0,
                          adv_shares=60_000, spread_bps=15.0, sigma_daily=0.012,
                          zero_prob=(0.00, 0.03, 0.25), block_discount=0.015),
    "mid": StockProfile("mid", "Capitalisation moyenne", price=210.0,
                        adv_shares=15_000, spread_bps=60.0, sigma_daily=0.016,
                        zero_prob=(0.10, 0.30, 0.70), block_discount=0.03),
    "small": StockProfile("small", "Petite capitalisation", price=85.0,
                          adv_shares=6_000, spread_bps=150.0, sigma_daily=0.022,
                          zero_prob=(0.30, 0.55, 0.85), block_discount=0.05),
}

# ------------------------------------------------------------------ exécution
PARTICIPATION_CAP = 0.20          # au plus 20 % du volume de chaque barre
ORDER_SIZES_PCT_ADV = (0.05, 0.10, 0.20)
URGENCY_KT = 2.0                  # urgence de référence kappa*T d'Almgren-Chriss
FRONTIER_KT = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)

# ------------------------------------------------------------------ expériences
N_TRAIN_DAYS = 120                # historique pour estimer le HMM (≈ 6 mois)
N_TEST_DAYS = 2000                # journées simulées pour le backtest
DP_GRID = 161                     # points de grille pour l'inventaire
DP_VOLUME_NODES = 16              # nœuds de quadrature pour le volume

STRATEGIES = ("TWAP", "VWAP", "AC classique", "AC illiquide", "AC-HMM", "Oracle")
# palette catégorielle validée (ordre fixe, jamais recyclé)
COLORS = dict(zip(STRATEGIES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
REGIME_SHADES = ["#d6e6f9", "#f2f2f2", "#fbe1d3"]   # fonds Liquide / Normal / Sec
