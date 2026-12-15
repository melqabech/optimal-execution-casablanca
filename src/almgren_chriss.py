"""Modèle d'Almgren-Chriss (2000) : solutions fermées et frontière efficiente.

Vente de X titres en N tranches. Notations discrètes (pas = 1 barre) :
  x_j : inventaire après j tranches (x_0 = X, x_N = 0), n_j = x_{j-1} - x_j
  coût espéré   E = sum_j (h n_j + eta n_j²) + gamma X² / 2
  variance      Var = sum_{j=1}^{N-1} sigma² x_j²           (sigma en MAD par barre)
Le programme min E + lambda Var donne x_{j-1} - 2 x_j + x_{j+1} = (q / eta) x_j avec
q = lambda sigma², d'où

  x_j = X sinh(kappa (N - j)) / sinh(kappa N),   2 (cosh kappa - 1) = q / eta.

En temps continu : x(t) = X sinh(kappa (T - t)) / sinh(kappa T), kappa = sqrt(lambda sigma² / eta).
"""
import numpy as np


def kappa_from_q(q, eta):
    return np.arccosh(1 + q / (2 * eta))


def q_from_kappa(kappa, eta):
    return 2 * eta * (np.cosh(kappa) - 1)


def trajectory(X, N, eta, q):
    """Inventaire optimal x_0..x_N (formule fermée en sinh)."""
    j = np.arange(N + 1)
    k = kappa_from_q(q, eta)
    if k < 1e-10:
        return X * (1 - j / N)
    return X * np.sinh(k * (N - j)) / np.sinh(k * N)


def riccati_trajectory(X, N, eta, q):
    """Même solution par programmation dynamique : V_t(x) = a_t x².

    a_{N-1} = eta ;  b_t = q + a_{t+1} ;  a_t = eta b_t / (eta + b_t) ;  x_{t+1} = eta x_t / (eta + b_t).
    """
    a = np.empty(N)
    a[N - 1] = eta
    for t in range(N - 2, -1, -1):
        b = q + a[t + 1]
        a[t] = eta * b / (eta + b)
    x = np.empty(N + 1)
    x[0] = X
    for t in range(N - 1):
        x[t + 1] = eta * x[t] / (eta + q + a[t + 1])
    x[N] = 0.0
    return x


def cost_moments(x, eta, sigma, half_spread=0.0, gamma=0.0):
    """Espérance et variance du coût d'exécution (MAD) d'une trajectoire déterministe."""
    n = -np.diff(x)
    X = x[0]
    E = half_spread * n.sum() + eta * (n ** 2).sum() + gamma * X ** 2 / 2
    V = sigma ** 2 * (x[1:-1] ** 2).sum()
    return E, V


def efficient_frontier(X, N, eta, sigma, kappas, half_spread=0.0, gamma=0.0):
    rows = []
    for k in kappas:
        q = q_from_kappa(k, eta)
        x = trajectory(X, N, eta, q)
        E, V = cost_moments(x, eta, sigma, half_spread, gamma)
        rows.append({"kappaT": k * N, "lambda": q / sigma ** 2, "E": E, "std": np.sqrt(V)})
    return rows


def regime_riccati(X, N, eta, q, P, regimes):
    """Almgren-Chriss à changement de régime markovien observé (sans fourchette ni contrainte).

    V_t(x, k) = a_t(k) x²,  a_{N-1}(k) = eta_k,
    b_t(k) = q_k + sum_j P_kj a_{t+1}(j),  a_t(k) = eta_k b_t(k) / (eta_k + b_t(k)),
    inventaire après la barre t : x_{t+1} = eta_k x_t / (eta_k + b_t(k)) avec k = régime en t.
    Renvoie la trajectoire x_0..x_N pour une suite de régimes donnée, et les a_t(k).
    """
    eta, q = np.asarray(eta, float), np.asarray(q, float)
    K = len(eta)
    a = np.empty((N, K))
    a[N - 1] = eta
    for t in range(N - 2, -1, -1):
        b = q + P @ a[t + 1]
        a[t] = eta * b / (eta + b)
    x = np.empty(N + 1)
    x[0] = X
    for t in range(N - 1):
        k = regimes[t]
        b = q[k] + P[k] @ a[t + 1]
        x[t + 1] = eta[k] * x[t] / (eta[k] + b)
    x[N] = 0.0
    return x, a
