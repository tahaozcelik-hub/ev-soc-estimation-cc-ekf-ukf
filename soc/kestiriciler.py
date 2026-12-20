"""SOC kestiricileri: Coulomb sayma, EKF (1RC/2RC) ve UKF (2RC).

Model (n RC kolu): x = [SOC, v1, ..., vn]
    x[k+1] = A x[k] + B i[k]
    y[k]   = OCV(SOC) - sum(v) - R0 i[k]
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ortak.batarya import docv, ocv  # noqa: E402


class ECM:
    def __init__(self, R0, R, tau, Q_Ah=5.0, dt=1.0, ocv_f=None, docv_f=None):
        self.ocv_f = ocv if ocv_f is None else ocv_f
        self.docv_f = docv if docv_f is None else docv_f
        self.R0 = R0
        self.R = np.atleast_1d(R).astype(float)
        self.a = np.exp(-dt / np.atleast_1d(tau))
        self.n = 1 + len(self.R)
        self.Q = Q_Ah * 3600.0
        self.dt = dt
        self.A = np.diag(np.concatenate([[1.0], self.a]))
        self.B = np.concatenate([[-dt / self.Q], self.R * (1 - self.a)])

    def f(self, x, i):
        return self.A @ x + self.B * i

    def h(self, x, i):
        return self.ocv_f(x[0]) - np.sum(x[1:]) - self.R0 * i


def coulomb_sayma(I, soc0, Q_Ah=5.0, dt=1.0, eta_sarj=1.0):
    """Coulomb sayma; eta_sarj < 1 ise sarj (I < 0) akimlari Coulomb verimiyle olceklenir."""
    Ie = np.where(I < 0, eta_sarj * I, I)
    return soc0 - np.concatenate([[0.0], np.cumsum(Ie[:-1])]) * dt / (Q_Ah * 3600.0)


def _ayar(model, soc0, P0_soc, q_soc, q_v, r):
    x = np.zeros(model.n)
    x[0] = soc0
    P = np.diag([P0_soc] + [1e-4] * (model.n - 1))
    Qn = np.diag([q_soc] + [q_v] * (model.n - 1))
    return x, P, Qn, r


def ekf(I, V, model, soc0, P0_soc=0.04, q_soc=1e-6, q_v=1e-6, r=1e-3):
    x, P, Qn, R = _ayar(model, soc0, P0_soc, q_soc, q_v, r)
    n = len(I)
    S = np.empty(n)
    Hv = -np.ones(model.n - 1)
    t0 = time.perf_counter()
    for k in range(n):
        # guncelleme (olcum)
        H = np.concatenate([[model.docv_f(x[0])], Hv])
        y = V[k] - model.h(x, I[k])
        PH = P @ H
        K = PH / (H @ PH + R)
        x = x + K * y
        x[0] = min(max(x[0], 0.0), 1.0)
        P = P - np.outer(K, PH)
        S[k] = x[0]
        # ongorme (zaman)
        x = model.f(x, I[k])
        P = model.A @ P @ model.A.T + Qn
    return S, (time.perf_counter() - t0) / n


def _karekok(P):
    """Cholesky; sayisal olarak pozitif tanimliligini yitirirse ozdeger kirpmali karekok."""
    try:
        return np.linalg.cholesky(P)
    except np.linalg.LinAlgError:
        w, U = np.linalg.eigh(0.5 * (P + P.T))
        return U * np.sqrt(np.clip(w, 1e-14, None))


def ukf(I, V, model, soc0, P0_soc=0.04, q_soc=1e-6, q_v=1e-6, r=1e-3, alfa=1.0, beta=2.0, kappa=0.0):
    x, P, Qn, R = _ayar(model, soc0, P0_soc, q_soc, q_v, r)
    L = model.n
    lam = alfa ** 2 * (L + kappa) - L
    Wm = np.full(2 * L + 1, 0.5 / (L + lam))
    Wc = Wm.copy()
    Wm[0] = lam / (L + lam)
    Wc[0] = Wm[0] + (1 - alfa ** 2 + beta)
    n = len(I)
    S = np.empty(n)
    t0 = time.perf_counter()
    for k in range(n):
        # guncelleme
        Sq = _karekok((L + lam) * P)
        X = np.vstack([x, x + Sq.T, x - Sq.T])
        X[:, 0] = np.clip(X[:, 0], 0.0, 1.0)
        Y = model.ocv_f(X[:, 0]) - X[:, 1:].sum(1) - model.R0 * I[k]
        y_ort = Wm @ Y
        dY, dX = Y - y_ort, X - x
        Pyy = Wc @ (dY * dY) + R
        Pxy = (Wc * dY) @ dX
        K = Pxy / Pyy
        x = x + K * (V[k] - y_ort)
        x[0] = min(max(x[0], 0.0), 1.0)
        P = P - np.outer(K, K) * Pyy
        P = 0.5 * (P + P.T)
        S[k] = x[0]
        # ongorme (dogrusal durum gecisi -> kesin yayilim)
        x = model.f(x, I[k])
        P = model.A @ P @ model.A.T + Qn
    return S, (time.perf_counter() - t0) / n
