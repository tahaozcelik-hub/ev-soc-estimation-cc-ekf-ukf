"""HPPC benzeri darbe testi ve esdeger devre parametre tanilamasi (en kucuk kareler)."""
import numpy as np
from scipy.optimize import least_squares

from kestiriciler import ECM, ocv

BLOK = [(10, 10.0), (40, 0.0), (10, -7.5), (600, 0.0), (720, 2.5), (1800, 0.0)]  # (sure s, akim A)


def hppc_profili(adim=9, on_bekleme=1800):
    I = [np.zeros(on_bekleme)]
    for _ in range(adim):
        for sure, akim in BLOK:
            I.append(np.full(sure, akim))
    return np.concatenate(I)


def _model_gerilim(theta, I, soc, n_rc):
    R0 = theta[0]
    R, tau = theta[1::2][:n_rc], theta[2::2][:n_rc]
    m = ECM(R0, R, tau)
    v = np.zeros(n_rc)
    out = np.empty(len(I))
    for k, i in enumerate(I):
        out[k] = ocv(soc[k]) - v.sum() - R0 * i
        v = m.a * v + m.R * (1 - m.a) * i
    return out


def tanila(I, V, soc, n_rc, on_bekleme=1800):
    """Her SOC blogu icin parametreleri kestirir. Donus: liste[dict]."""
    L = sum(s for s, _ in BLOK)
    sonuc = []
    bas = on_bekleme
    if n_rc == 1:      # tek kol hizli ve yavas dinamigi birlikte temsil eder
        x0, alt, ust = [0.02, 0.02, 100.0], [1e-4, 1e-4, 1.0], [0.2, 0.2, 3000.0]
    else:              # tau1 < 60 s < tau2: kollarin yer degistirmesini onler
        x0, alt, ust = [0.02, 0.01, 20.0, 0.01, 300.0], [1e-4, 1e-4, 1.0, 1e-4, 60.0], [0.2, 0.2, 60.0, 0.2, 3000.0]
    while bas + L <= len(I):
        sl = slice(bas, bas + L)
        r = least_squares(lambda th: _model_gerilim(th, I[sl], soc[sl], n_rc) - V[sl], x0,
                          bounds=(alt, ust), x_scale="jac")
        d = {"soc": float(soc[bas]), "R0": r.x[0], "rmse_mV": 1e3 * np.sqrt(np.mean(r.fun ** 2))}
        for j in range(n_rc):
            d[f"R{j + 1}"], d[f"tau{j + 1}"] = r.x[1 + 2 * j], r.x[2 + 2 * j]
        sonuc.append(d)
        bas += L
    return sonuc
