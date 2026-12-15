# Faits stylisés et hypothèses de calibration

Les sites de cotation (Bourse de Casablanca, Investing, Yahoo, Stooq) n'étaient pas accessibles
depuis l'environnement où le projet a été développé. **Toutes les données du projet sont donc
simulées.** Le simulateur est calibré sur les ordres de grandeur publics suivants ; les
paramètres exacts sont dans `src/config.py`.

## Règles de marché (sources officielles)
| Élément | Valeur retenue | Source |
|---|---|---|
| Séance en continu | 10h00 → 15h30 (pré-ouverture à 9h00) → 66 barres de 5 min | [AMMC, conditions d'exécution des ordres](https://www.ammc.ma/fr/espace-epargnants/modalites-pratiques-dune-seance-boursiere) |
| Modes de cotation | continu pour les valeurs liquides, fixing pour les autres | AMMC (même page) |
| Seuil de variation | ±6 % par rapport à la veille ; au-delà, réservation de la valeur | AMMC (même page) |
| Pas de cotation | 0,01 MAD sous 100 MAD, 0,1 MAD de 100 à 1 000 MAD, 1 MAD au-delà | **hypothèse**, à vérifier dans l'Instruction générale de la Bourse |
| Marché de blocs | sortie possible du résidu, avec une décote de 1,5 % / 3 % / 5 % selon le profil | **hypothèse de modélisation** |

## Ordres de grandeur de liquidité
| Élément | Valeur | Source |
|---|---|---|
| Volume 2025 | 161,1 Md MAD, dont 120,9 Md MAD sur le marché central et 16,3 Md MAD sur le marché de blocs | [Médias24, bilan 2025](https://medias24.com/2026/01/02/bourse-de-casablanca-bilan-de-lannee-2025-1605317/) |
| Volume central moyen | ≈ 480 M MAD par séance (120,9 Md / ≈ 250 séances), très concentré sur quelques valeurs | calcul |
| Capitalisation fin 2025 | 1 040,7 Md MAD | Médias24 |
| Volatilité et liquidité | les valeurs en continu sont plus volatiles que celles au fixing ; environ la moitié des titres montre une indépendance des variations | [Ferrouhi et Ezzahid, MPRA 77322](https://ideas.repec.org/p/pra/mprapa/77322.html) |

## Profils stylisés (pas des valeurs réelles)
| Profil | Cours | ADV (régime Normal) | Fourchette Normal | Vol. quotidienne | Barres vides (L / N / S) |
|---|---|---|---|---|---|
| Grande capitalisation (type MASI 20) | 520 MAD | 60 000 titres ≈ 31 M MAD | 15 bps | 1,2 % | 0 % / 3 % / 25 % |
| Capitalisation moyenne | 210 MAD | 15 000 titres ≈ 3,2 M MAD | 60 bps | 1,6 % | 10 % / 30 % / 70 % |
| Petite capitalisation | 85 MAD | 6 000 titres ≈ 0,5 M MAD | 150 bps | 2,2 % | 30 % / 55 % / 85 % |

Régimes : le volume moyen vaut ×2 / ×1 / ×0,3, la fourchette ×0,75 / ×1 / ×1,6 et la volatilité
×0,8 / ×1 / ×1,4 (Liquide / Normal / Sec). Les durées moyennes sont de 20 à 25 barres
(environ 2 heures).

## Pour passer aux données réelles
Exporter des barres de 5 minutes (date, bar, mid, bid, ask, volume) au format décrit dans
`src/data_io.py`, puis remplacer `mk.simulate` par `data_io.load_bars` dans `run_pipeline.py`.
Le HMM et la programmation dynamique ne dépendent que de ces observations. Seul le coefficient
d'impact (theta) ne peut pas être estimé sans ses propres ordres : il faut le calibrer sur des
exécutions réelles ou le traiter en analyse de sensibilité (voir le scénario « impact réel 50 %
plus fort » dans le rapport).
