#import "_tables.typ": *

#set document(title: "Exécution optimale sur un marché peu liquide", author: "Mohammed El Qabech")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.3cm), numbering: "1",
  header: context { if counter(page).get().first() > 1 [ #set text(8pt, fill: luma(110)); Exécution optimale sur un marché peu liquide #h(1fr) M. El Qabech ] })
#set text(font: ("Libertinus Serif", "New Computer Modern"), size: 10.5pt, lang: "fr")
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => { v(0.6em); text(13pt, it); v(0.25em) }
#show heading.where(level: 2): it => { v(0.3em); text(11pt, it); v(0.1em) }
#set math.equation(numbering: "(1)")
#show figure.caption: set text(9pt)
#show table: set text(8.6pt)
#let note(body) = block(fill: luma(244), inset: 8pt, radius: 3pt, width: 100%, text(9.5pt, body))

#align(center)[
  #text(16pt, weight: "bold")[Exécution optimale sur un marché peu liquide]
  #v(0.2em)
  #text(12pt)[Almgren-Chriss à régimes de liquidité cachés, appliqué à la Bourse de Casablanca]
  #v(0.5em)
  Mohammed El Qabech · INSEA, filière EASBD · décembre 2026
]

#v(0.6em)
#note[
*Résumé.* Le modèle d'Almgren et Chriss (2000) suppose un marché profond : on peut vendre à chaque instant, avec une fourchette négligeable et des paramètres constants. Sur un marché frontière comme la Bourse de Casablanca, une barre de 5 minutes sur trois peut être vide, la fourchette dépasse souvent 50 points de base, et la liquidité alterne entre phases actives et phases sèches. Ce projet (i) adapte Almgren-Chriss à ces frictions (fourchette, plafond de participation, barres sans échange, seuil de réservation de ±6 %, sortie par le marché de blocs) ; (ii) modélise la liquidité par une chaîne de Markov cachée à trois régimes, estimée par un *HMM à émissions zéro-inflatées* ; (iii) résout l'exécution par programmation dynamique à régimes et l'applique en information incomplète avec la croyance filtrée du HMM (politique QMDP). Sur 2 000 journées simulées par configuration, la stratégie AC-HMM réduit l'*implementation shortfall* de 8 à 22 % par rapport au TWAP et de 2 à 16 points de base par rapport à un Almgren-Chriss adapté mais sans régimes. Elle capte 54 à 79 % du gain d'un oracle qui connaîtrait le régime. Le gain résiste à neuf scénarios de mauvaise spécification.

*Statut des données.* Les données sont *simulées*. Les sites de cotation n'étaient pas accessibles depuis l'environnement de développement ; le simulateur est calibré sur des règles de marché officielles (AMMC) et des ordres de grandeur publics (§2). Le code lit aussi de vraies barres de 5 minutes (`src/data_io.py`) : le passage aux données réelles est la première extension prévue.
]

= Motivation et question

Un gérant marocain qui doit céder 10 % du volume quotidien d'une valeur moyenne fait face à trois difficultés absentes des marchés profonds. D'abord, *le volume est rare et intermittent* : s'il envoie un ordre dans une barre vide, il n'est pas exécuté. Ensuite, *la fourchette est un coût de premier ordre* : une demi-fourchette de 30 points de base pèse autant que l'impact de marché. Enfin, *la liquidité change d'état* au cours de la séance, et cet état n'est pas observé directement : on n'observe que des volumes, des fourchettes et des rendements bruités.

La question est donc : *comment exécuter un ordre lorsque la liquidité est rare, coûteuse et gouvernée par un état caché ?* Les travaux sur l'exécution optimale portent surtout sur des marchés très liquides ; les marchés frontières, où ces frictions dominent, sont peu étudiés.

*Lien avec mon stage de recherche* (EHTP / CRESE / INSEA, « Strategic Trade Execution under Incomplete Information about Competitors' Trading Urgency »). Le stage modélise l'*urgence cachée des concurrents* (HMM, inférence bayésienne, jeux, contrôle stochastique). Ce projet utilise les mêmes outils mais sur un autre état caché : la *liquidité du marché lui-même*, sur un terrain précis, la Bourse de Casablanca. Les deux sont complémentaires : la §8 propose de les combiner.

= Données et faits stylisés

== Règles de marché retenues
La séance en continu va de 10h00 à 15h30, soit $N = 66$ barres de 5 minutes. Le cours ne peut pas s'écarter de plus de 6 % de la référence ; au-delà, la valeur est réservée et aucune transaction n'a lieu (AMMC). Les valeurs peu liquides cotent au fixing ; on s'intéresse ici aux valeurs en continu. Le pas de cotation (0,01 / 0,1 / 1 MAD selon la tranche de cours) est une hypothèse à vérifier dans l'Instruction générale. Le résidu non exécuté en fin de séance peut être cédé sur le marché de blocs avec une décote $delta$ (1,5 %, 3 % et 5 % selon le profil, hypothèse). En 2025, le marché central a traité 120,9 Md MAD, soit environ 480 M MAD par séance, très concentrés sur quelques valeurs ; le marché de blocs a traité 16,3 Md MAD (Médias24, bilan 2025).

== Simulateur
Le régime $R_t in {"Liquide", "Normal", "Sec"}$ suit une chaîne de Markov de matrice $P$ (durées moyennes de 20 à 25 barres). Conditionnellement à $R_t = k$ :
$ V_t = 0 "avec probabilité" z_k, quad log V_t - log u(t) tilde cal(N)(mu_k, tau_k^2) "sinon", $
$ log s_t tilde cal(N)(a_k, b_k^2) "arrondi au pas de cotation", quad r_t tilde cal(N)(0, sigma_k^2), $
où $u(t)$ est le profil intrajournalier en U. Trois profils stylisés (pas des valeurs réelles) couvrent la cote : une grande capitalisation de type MASI 20, une capitalisation moyenne et une petite (tableau 1).

#figure(tab_faits, caption: [Faits stylisés des 120 journées d'entraînement simulées.]) <tab-faits>

#figure(image("figures/01_journee_type.png", width: 88%), caption: [Une journée simulée (capitalisation moyenne). Les phases sèches combinent barres vides, fourchette large et volatilité plus forte.])

= Modèle

== Almgren-Chriss en temps discret
On vend $X$ titres en $N$ barres. Notons $x_j$ l'inventaire après $j$ tranches ($x_0 = X$, $x_N = 0$) et $n_j = x_(j-1) - x_j$. Avec un impact temporaire linéaire $eta$, une demi-fourchette $h$, un impact permanent $gamma$ et une volatilité $sigma$ (en MAD par barre) :
$ EE[C] = sum_j (h n_j + eta n_j^2) + gamma X^2 / 2, quad "Var"[C] = sigma^2 sum_(j=1)^(N-1) x_j^2 . $
Minimiser $EE[C] + lambda "Var"[C]$ donne l'équation d'Euler-Lagrange $x_(j-1) - 2 x_j + x_(j+1) = (q \/ eta) x_j$ avec $q = lambda sigma^2$, d'où
$ x_j = X (sinh(kappa (N - j))) / (sinh(kappa N)), quad 2 (cosh kappa - 1) = q / eta . $ <ac>
Le paramètre d'urgence $kappa N$ résume l'arbitrage entre coût et risque ; on fixe $kappa N = 2$ dans le régime Normal pour définir l'aversion au risque $lambda$ de référence. De façon équivalente, la programmation dynamique avec $V_t (x) = a_t x^2$ donne la récurrence de Riccati $a_(N-1) = eta$, $a_t = eta b_t \/ (eta + b_t)$ avec $b_t = q + a_(t+1)$ ; les tests unitaires vérifient l'égalité avec @ac.

#figure(image("figures/05_almgren_chriss.png", width: 92%), caption: [Trajectoires d'Almgren-Chriss et frontière efficiente (capitalisation moyenne, régime Normal, sans frictions de volume).])

== Adaptations à un marché peu liquide
Quatre frictions sont ajoutées. (1) *Exécution partielle* : un ordre $n_t$ n'est exécuté qu'à hauteur de $f_t = min(n_t, rho V_t)$, avec un plafond de participation $rho = 20 %$ ; une barre vide n'exécute rien. (2) *Fourchette* : chaque titre vendu paie $h_k = s_k \/ 2$. (3) *Réservation* : aucune exécution si le cours sort de ±6 %. (4) *Marché de blocs* : le résidu $x_N$ est cédé à $P_N (1 - delta)$. L'impact temporaire dépend du régime, $eta_k = theta s_k \/ m_k$ ($m_k$ volume moyen par barre) : vendre un volume moyen de barre coûte $theta$ fourchettes de plus. L'impact permanent vaut $gamma = 0,2 thin eta_"Normal"$.

== Contrôle optimal à régimes
L'état est $(t, x, k)$. L'équation de Bellman s'écrit
$ V_t (x, k) = min_(0 <= n <= x) EE_V [ h_k f + eta_k f^2 + lambda (P_0 sigma_k)^2 (x - f)^2 + sum_(k') P_(k k') V_(t+1)(x - f, k') ], quad V_N (x, k) = delta P_0 x, $ <bellman>
avec $f = min(n, rho V)$ et $V$ le volume aléatoire de la barre, y compris sa masse en zéro. On la résout sur une grille de 161 inventaires, avec une quadrature à 16 nœuds pour le volume. Sans fourchette ni contrainte de volume, la solution reste quadratique et suit une *récurrence de Riccati à régimes* :
$ a_(N-1)(k) = eta_k, quad b_t (k) = q_k + sum_j P_(k j) a_(t+1)(j), quad a_t (k) = (eta_k b_t (k)) / (eta_k + b_t (k)), $
que la DP numérique retrouve (test unitaire). Le terme $delta P_0 x$ crée un arbitrage explicite entre marché central et marché de blocs : au-delà d'un certain inventaire, il est moins cher de garder le résidu pour le bloc que de payer la fourchette et l'impact en phase sèche (figure 3).

#figure(image("figures/06_politique_dp.png", width: 95%), caption: [Politique optimale par régime. En régime Sec, l'algorithme vend peu et attend ; en fin de séance, le plateau marque le volume qu'on peut espérer exécuter, le reste part en bloc.]) <fig-pol>

== Information incomplète : HMM zéro-inflaté et politique QMDP
Le régime n'est pas observé. On estime un HMM dont les émissions reprennent la structure du simulateur, en particulier une *masse en zéro* pour le volume. C'est essentiel : sur $log(1 + V)$, la masse en zéro crée une loi bimodale qu'un HMM gaussien explique en consacrant un état aux barres vides, au lieu de suivre la liquidité. L'estimation se fait par Baum-Welch (EM, quatre initialisations) ; les étapes M sont en forme fermée, par exemple
$ hat(z)_k = (sum_t gamma_t (k) bb(1)_(V_t = 0)) / (sum_t gamma_t (k)), quad hat(mu)_k = (sum_t gamma_t (k) bb(1)_(V_t > 0) log tilde(V)_t) / (sum_t gamma_t (k) bb(1)_(V_t > 0)) . $
En ligne, on n'utilise que la *croyance prédictive* $pi_t = PP(R_t | cal(F)_(t-1))$, calculée par le filtre avant : aucune information future n'est utilisée (test unitaire dédié). La décision suit l'approximation QMDP (Littman, Cassandra et Kaelbling, 1995) :
$ n_t = arg min_n sum_k pi_t (k) thin Q_t (x_t, n, k), $
où $Q_t$ est la fonction de valeur de @bellman calculée *avec les paramètres estimés* par le HMM, et non avec les vrais.

= Estimation des régimes

Le BIC choisit $K = 3$ pour les trois profils (tableau 2) et les paramètres sont bien retrouvés à partir de 120 jours (tableau 4). La croyance prédictive, seule utilisable en temps réel, identifie le bon régime dans 81 à 83 % des barres. Un HMM gaussien standard (`hmmlearn`), même avec la permutation d'états la plus favorable, plafonne à 46-60 % : ignorer la masse en zéro détruit l'information.

#grid(columns: (1fr, 1.6fr), gutter: 10pt,
  figure(tab_bic, caption: [BIC selon le nombre d'états.]),
  figure(tab_precision, caption: [Précision de la détection des régimes sur 2 000 jours de test (%).]),
)
#figure(tab_params, caption: [Paramètres vrais et estimés (capitalisation moyenne, 120 jours).])
#figure(image("figures/04_filtre_hmm.png", width: 85%), caption: [Croyance prédictive du filtre au cours d'une journée de test.])

= Résultats d'exécution

== Protocole
Pour chaque profil et chaque taille d'ordre (5, 10 et 20 % de l'ADV), six stratégies sont évaluées sur les *mêmes* 2 000 journées simulées (nombres aléatoires communs) : *TWAP* et *VWAP* avec rattrapage du retard ; *AC classique*, la trajectoire @ac avec les paramètres moyens, sans fourchette ni contrainte ; *AC illiquide*, la DP @bellman à un seul régime estimé ; *AC-HMM*, la DP à trois régimes estimés, pilotée par la croyance filtrée ; et *Oracle*, la DP avec les vrais paramètres et le vrai régime. Le critère est l'implementation shortfall $"IS" = 10^4 (X P_0 - "produit") \/ (X P_0)$ en points de base, résidu en bloc compris. Les différences sont testées par $t$ apparié.

== Résultats principaux

#figure(image("figures/07_backtest_cout_moyen.png", width: 100%), caption: [IS moyen d'un ordre de 10 % de l'ADV.])

#figure(tab_bt_mid, caption: [Capitalisation moyenne, 10 % de l'ADV (bps ; 2 000 journées).])
#figure(tab_bt_small, caption: [Petite capitalisation, 10 % de l'ADV (bps).])

#figure(tab_voi, caption: [Décomposition des gains (bps). « Part captée » = (AC illiq. − AC-HMM) / (AC illiq. − Oracle), calculée seulement quand le gain de l'oracle dépasse 2 bps.]) <tab-voi>

Trois résultats se dégagent.

+ *Modéliser les frictions rapporte plus que tout le reste sur les petites valeurs.* Passer de l'AC classique à l'AC illiquide fait gagner 22 à 33 bps en petite capitalisation et 3 à 7 bps en capitalisation moyenne, mais presque rien en grande capitalisation, où le modèle d'Almgren-Chriss reste adapté. L'AC classique envoie ses ordres sans tenir compte du volume disponible : il accumule du retard puis le rattrape avec un fort impact (97 bps d'impact contre 60 pour l'AC illiquide en petite capitalisation).
+ *Connaître le régime ajoute un gain significatif, croissant avec l'illiquidité.* L'AC-HMM bat l'AC illiquide de 2,2 à 2,8 bps en capitalisation moyenne et de 9,8 à 15,8 bps en petite capitalisation, avec des statistiques $t$ entre 5 et 17. En grande capitalisation, le gain (0,3 à 0,7 bp) n'est significatif que pour l'ordre de 20 % de l'ADV. Le mécanisme est visible sur la figure 7 : l'algorithme vend dans les phases liquides et attend dans les phases sèches, ce qui réduit surtout l'impact temporaire (figure 6).
+ *Le filtre capte l'essentiel de la valeur de l'information* : 54 à 79 % du gain de l'oracle sur les valeurs moyennes et petites, alors que la croyance prédictive ne se trompe de régime qu'une fois sur cinq.

Remarque : l'oracle n'a pas toujours l'IS moyen le plus bas (grande capitalisation, 20 %). La DP minimise une combinaison coût et risque, pas l'IS moyen seul, et l'écart est alors de l'ordre du bruit de grille.

#figure(image("figures/08_decomposition_cout.png", width: 78%), caption: [Décomposition du coût hors risque de prix.])
#figure(image("figures/09_trajectoires_journee.png", width: 88%), caption: [Trajectoires d'inventaire sur une journée qui passe d'une phase liquide à une phase sèche.])

== Frontière coût-risque simulée
En faisant varier l'urgence $kappa T$ de 0,25 à 8, on obtient les frontières de la figure 8. Contrairement au cas théorique, *le coût moyen n'est pas monotone en urgence* : un algorithme trop patient laisse un résidu important qui part en bloc avec une décote. L'optimum se situe vers $kappa T approx 2$. À toute urgence, l'AC-HMM domine l'AC illiquide, qui domine l'AC classique, et le TWAP est dominé.

#figure(image("figures/10_frontiere_simulee.png", width: 72%), caption: [Frontières simulées (capitalisation moyenne, 10 % de l'ADV).])

= Robustesse

Neuf scénarios testent ce qui peut mal tourner en pratique (tableau 8, figure 9) : nombre d'états erroné, marché mal spécifié (rendements de Student à 4 degrés de liberté, bruits AR(1) sur le volume et la fourchette, absents du HMM), dérive des régimes après l'estimation, historique de 20 jours seulement, plafond de participation de 10 % ou 30 %, et impact réel 50 % plus fort que celui supposé. *Le gain de l'AC-HMM reste positif et significatif dans tous les cas*, de 1,2 bp (régimes moins contrastés que prévu) à 5,0 bps (régimes plus contrastés). Il est plus faible quand la participation est plafonnée à 10 % : la contrainte de volume laisse alors peu de marge pour choisir ses moments.

#figure(tab_rob, caption: [IS moyen (bps) selon le scénario ; capitalisation moyenne, 10 % de l'ADV.])
#figure(image("figures/11_robustesse.png", width: 74%), caption: [Gain de l'AC-HMM sur l'AC illiquide, IC à 95 %.])

= Limites

- *Données simulées.* Les ordres de grandeur sont publics, mais les régimes, les fourchettes et les volumes intrajournaliers ne sont pas estimés sur de vraies données de la Bourse de Casablanca. Le résultat montre une méthode et un mécanisme, pas un gain chiffré sur une valeur réelle.
- *Impact linéaire*, sans résilience du carnet. Un impact en racine carrée (Almgren et al., 2005) ou transitoire (Obizhaeva et Wang, 2013) serait plus réaliste ; la DP s'y prête sans changement de structure.
- *QMDP* est une approximation : elle suppose que l'incertitude sur le régime disparaît après la décision, et sous-évalue donc la valeur de l'attente pour s'informer. Une résolution sur l'espace des croyances (POMDP) est possible avec $K = 3$.
- *Coefficient d'impact $theta$* : il n'est pas identifiable sans ses propres exécutions. Le scénario « impact 50 % plus fort » montre que la conclusion ne dépend pas de sa valeur exacte.
- La décote du marché de blocs et le pas de cotation sont des hypothèses.

= Extensions

+ *Données réelles* : estimer le HMM sur des barres de 5 minutes de valeurs du MASI (format déjà pris en charge par `src/data_io.py`), puis comparer les régimes détectés avec les annonces de résultats et les fixings.
+ *Lien avec le stage* : ajouter l'urgence des concurrents comme second état caché, $(R_t, theta_t)$, avec impact croisé $beta v_t v_t^c$. La liquidité observée mélange alors l'état du marché et l'activité des concurrents, ce qui pose un problème d'identification intéressant.
+ *Temps continu* : écrire l'équation HJB à régimes et comparer avec la DP discrète ; étendre au cas d'un portefeuille de plusieurs valeurs corrélées.

= Reproductibilité

```
pip install -r requirements.txt
python run_pipeline.py              # ≈ 2 min sur 4 cœurs ; --fast pour 300 jours
pytest -q tests                     # 11 tests
python reports/build_report.py      # ce PDF
```
Graine fixe (2027) ; tableaux dans `reports/tables/`, résultats dans `reports/results.json`.

= Références

#set par(justify: false)
#text(9.5pt)[
- Almgren, R. et Chriss, N. (2000). Optimal execution of portfolio transactions. _Journal of Risk_, 3(2), 5-39.
- Almgren, R., Thum, C., Hauptmann, E. et Li, H. (2005). Direct estimation of equity market impact. _Risk_, 18(7).
- Bertsimas, D. et Lo, A. (1998). Optimal control of execution costs. _Journal of Financial Markets_, 1(1), 1-50.
- Cartea, Á., Jaimungal, S. et Penalva, J. (2015). _Algorithmic and High-Frequency Trading_. Cambridge University Press.
- Guéant, O. (2016). _The Financial Mathematics of Market Liquidity_. Chapman & Hall/CRC.
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. _Econometrica_, 57(2), 357-384.
- Lambert, D. (1992). Zero-inflated Poisson regression. _Technometrics_, 34(1), 1-14.
- Littman, M., Cassandra, A. et Kaelbling, L. (1995). Learning policies for partially observable environments: scaling up. _ICML_.
- Obizhaeva, A. et Wang, J. (2013). Optimal trading strategy and supply/demand dynamics. _Journal of Financial Markets_, 16(1), 1-32.
- Rabiner, L. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. _Proceedings of the IEEE_, 77(2), 257-286.
- Ferrouhi, E. M. et Ezzahid, E. (2013). Trading mechanisms, return's volatility and efficiency in the Casablanca Stock Exchange. MPRA Paper 77322.
- AMMC. Les conditions d'exécution des ordres. ammc.ma (consulté en décembre 2026).
- Médias24 (2026). Bourse de Casablanca : les données clés d'une année 2025 en nette progression.
]
