"""Geriye donuk (backward-facing) boylamsal arac modeli.

Cevrimden hiz ve egim alinir; tekerlek kuvveti, motor torku ve hizi hesaplanir.
"""
from dataclasses import dataclass

import numpy as np

G = 9.81


@dataclass
class Arac:
    """C-segment elektrikli binek arac (temsili parametreler)."""
    m: float = 1680.0          # bos kutle + surucu [kg]
    delta: float = 1.05        # donen kutle katsayisi [-]
    cd: float = 0.29           # aerodinamik direnc katsayisi [-]
    A: float = 2.30            # on kesit alani [m^2]
    crr: float = 0.009         # yuvarlanma direnci katsayisi [-]
    rho: float = 1.2           # hava yogunlugu [kg/m^3]
    r_t: float = 0.316         # tekerlek yaricapi [m] (215/55 R17)
    i_g: float = 8.9           # sabit redüktör orani [-]
    eta_g: float = 0.97        # redüktor + diferansiyel verimi [-]
    P_yard: float = 300.0      # yardimci yukler [W]
    v_rejen_min: float = 5 / 3.6   # bu hizin altinda rejeneratif fren yok [m/s]


def boylamsal(cevrim, arac=Arac()):
    """Motor mili tork/hiz istegini ve kuvvet bilesenlerini dondurur."""
    v = cevrim["v"]
    th = cevrim["egim"]
    a = np.gradient(v, cevrim["t"])
    F_ivme = arac.delta * arac.m * a
    F_aero = 0.5 * arac.rho * arac.cd * arac.A * v ** 2
    F_yuv = np.where(v > 0.01, arac.crr * arac.m * G * np.cos(th), 0.0)
    F_egim = arac.m * G * np.sin(th)
    F = F_ivme + F_aero + F_yuv + F_egim
    T_teker = F * arac.r_t
    w_m = v / arac.r_t * arac.i_g                       # motor acisal hizi [rad/s]
    # cekiste dislide kayip motor torkunu artirir, frenlemede azaltir
    T_m = np.where(T_teker >= 0, T_teker / (arac.i_g * arac.eta_g),
                   T_teker * arac.eta_g / arac.i_g)
    return {"t": cevrim["t"], "v": v, "a": a, "F": F, "F_ivme": F_ivme, "F_aero": F_aero,
            "F_yuv": F_yuv, "F_egim": F_egim, "P_teker": F * v, "T_m": T_m, "w_m": w_m,
            "n_m": w_m * 60 / (2 * np.pi)}
