# Exécution optimale sur un marché peu liquide — Bourse de Casablanca

Projet de recherche appliquée en finance quantitative. Il adapte le modèle d'**Almgren-Chriss** à un marché frontière (fourchettes larges, barres sans échange, plafond de participation, seuil de réservation de ±6 %, sortie par le marché de blocs) et pilote l'exécution avec des **régimes de liquidité cachés** détectés par un **HMM à émissions zéro-inflatées**.

> **Données simulées.** Les sites de cotation n'étaient pas accessibles depuis l'environnement de développement. Le simulateur est calibré sur les règles officielles de l'AMMC et des ordres de grandeur publics ([`data/calibration/faits_stylises.md`](data/calibration/faits_stylises.md)). `src/data_io.py` lit de vraies barres de 5 minutes au même format : c'est la première extension prévue.

Rapport (9 pages, formules et résultats) : [`reports/rapport_execution_optimale.pdf`](reports/rapport_execution_optimale.pdf)

## Question
Comment exécuter un ordre quand la liquidité est **rare** (jusqu'à 50 % de barres vides), **coûteuse** (fourchette de 50 à 150 bps) et gouvernée par un **état caché** qui alterne entre phases liquides et sèches ?

Ce projet complète mon stage de recherche EHTP / CRESE / INSEA, qui porte sur l'urgence cachée des **concurrents**. Ici, l'état caché est la **liquidité du marché** lui-même, sur un terrain peu étudié.

## Méthode
| Étape | Contenu |
|---|---|
| 1. Simulateur | chaîne de Markov à 3 régimes (Liquide / Normal / Sec) ; volume zéro-inflaté log-normal, profil en U ; fourchette discrète au pas de cotation ; seuil ±6 % ; 3 profils (grande, moyenne, petite capitalisation) |
| 2. HMM zéro-inflaté | Baum-Welch codé à la main (étapes M en forme fermée), filtre en ligne sans regard vers le futur, Viterbi, sélection de K par BIC ; comparaison avec un HMM gaussien `hmmlearn` |
| 3. Almgren-Chriss | formule fermée en sinh, récurrence de Riccati, Riccati à régimes markoviens, frontière efficiente |
| 4. DP à régimes | Bellman sur (t, inventaire, régime) avec exécution partielle min(n, ρV), fourchette, impact dépendant du régime, résidu au marché de blocs |
| 5. Information incomplète | politique QMDP : n = argmin Σ_k π_t(k) Q_t(x, n, k), avec la croyance prédictive du HMM et les paramètres **estimés** |
| 6. Backtest | 6 stratégies × 3 profils × 3 tailles × 2 000 journées, nombres aléatoires communs, tests t appariés |
| 7. Robustesse | K erroné, marché mal spécifié (Student, AR(1)), dérive des régimes, historique court, plafond de participation, impact sous-estimé |

## Résultats (ordre de 10 % de l'ADV, IS moyen en bps, 2 000 journées)
| Stratégie | Grande cap. | Cap. moyenne | Petite cap. |
|---|---|---|---|
| TWAP | 26,7 | 107,4 | 286,0 |
| VWAP | 28,1 | 110,2 | 290,5 |
| AC classique | 23,5 | 102,0 | 280,1 |
| AC illiquide (DP, 1 régime) | 23,5 | 96,6 | 247,0 |
| **AC-HMM (DP à régimes + filtre)** | **22,9** | **93,7** | **232,9** |
| Oracle (régime connu) | 22,8 | 92,7 | 228,8 |

- **Détection** : le BIC retient 3 régimes ; la croyance prédictive (temps réel) identifie le bon régime dans 81 à 83 % des barres, contre 46 à 60 % pour un HMM gaussien standard.
- **Frictions** : modéliser fourchette, volume et marché de blocs fait gagner 22 à 33 bps sur les petites valeurs.
- **Régimes** : l'AC-HMM gagne encore 2 à 3 bps (capitalisation moyenne) et 10 à 16 bps (petite capitalisation) sur l'AC illiquide (t de 5 à 17). Sur les capitalisations moyenne et petite, il capte 54 à 79 % du gain de l'oracle. Toutes tailles confondues, il réduit le coût de 8 à 22 % par rapport au TWAP. L'oracle n'est pas une borne stricte de l'IS moyen : la DP minimise coût et risque, et l'AC-HMM le bat sur la grande capitalisation à 20 % de l'ADV.
- **Urgence** : en marché illiquide, le coût moyen n'est pas monotone en urgence, car trop de patience laisse un résidu vendu en bloc avec décote.
- **Robustesse** : le gain reste positif et significatif dans les 9 scénarios (de 1,2 à 5,0 bps).

## Structure
```
execution_casablanca/
├── data/
│   ├── calibration/faits_stylises.md   # règles de marché, ordres de grandeur, sources
│   ├── simulated/                      # barres d'entraînement simulées (générées)
│   └── raw/                            # emplacement pour de vraies barres de 5 min
├── notebooks/                          # 01 faits stylisés → 04 backtest (exécutés)
├── src/
│   ├── config.py           # hypothèses de calibration, graines
│   ├── market.py           # simulateur de régimes de liquidité, pas de cotation, profil en U
│   ├── hmm.py              # HMM zéro-inflaté : Baum-Welch, filtre, Viterbi, BIC
│   ├── almgren_chriss.py   # formules fermées, Riccati, Riccati à régimes, frontière
│   ├── dp.py               # programmation dynamique à régimes + politique QMDP
│   ├── strategies.py       # TWAP, VWAP, AC classique, AC illiquide, AC-HMM, Oracle
│   ├── backtest.py         # simulation vectorisée, implementation shortfall, tests appariés
│   ├── data_io.py          # lecture et contrôle de vraies barres
│   └── plots.py
├── reports/
│   ├── rapport.typ / rapport_execution_optimale.pdf
│   ├── build_report.py     # tableaux CSV → Typst → PDF
│   ├── figures/  tables/  results.json
├── tests/test_pipeline.py  # 11 tests (formules fermées = DP, EM monotone, pas de regard vers le futur…)
└── run_pipeline.py
```

## Reproduire
```bash
pip install -r requirements.txt
python run_pipeline.py            # ≈ 1 min 30 sur 4 cœurs (--fast : 300 journées)
pytest -q tests                   # 11 tests
python reports/build_report.py    # régénère le PDF
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

## Limites
Données simulées ; impact linéaire sans résilience ; QMDP plutôt qu'un POMDP exact ; coefficient d'impact non identifiable sans ses propres ordres (traité en sensibilité) ; décote de bloc et pas de cotation supposés. Détails et extensions (données réelles, couplage avec l'urgence des concurrents, HJB à régimes) dans le rapport.
