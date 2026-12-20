"""Referans ("gercek") hucre modeli ve olcum uretimi.

Kestiricilerin kullandigi modelden bilerek daha zengin tutulmustur:
  * 2RC esdeger devre, parametreler SOC ve sicakliga (Arrhenius) bagli
  * tek durumlu histerezis (Plett, 2004)
  * sicakliga bagli kapasite, sarjda Coulomb verimi
Boylece kestiriciler gercekci bir model uyumsuzlugu altinda sinanir.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ortak.batarya import ocv  # noqa: E402

T_REF = 298.15


@dataclass
class ReferansHucre:
    Q_Ah: float = 5.0
    R0: float = 0.022
    R1: float = 0.012
    tau1: float = 30.0
    R2: float = 0.010
    tau2: float = 400.0
    Ea_R: float = 3500.0       # Arrhenius aktivasyon sicakligi [K]
    M_hist: float = 0.012      # azami histerezis gerilimi [V]
    gamma: float = 50.0        # histerezis hiz katsayisi [-]
    eta_sarj: float = 0.995
    # revizyon (R1): hucreden hucreye degiskenlik ve model belirsizligi icin istege bagli terimler
    ocv_ofset: float = 0.0     # OCV egrisine sabit kayma [V]
    ocv_egim: float = 0.0      # OCV egrisine SOC ile dogrusal kayma [V / birim SOC]
    tau_us: float = 0.0        # tau_j(T) = tau_j * sic_carpani(T)**tau_us (0: sicakliktan bagimsiz)
    Q_carpan: float = 1.0      # kapasite carpani (hucreden hucreye degiskenlik)

    def soc_carpani(self, soc):
        """Direnclerin dusuk/yuksek SOC'deki artisi."""
        return 1.0 + 0.8 * np.exp(-soc / 0.1) + 0.4 * (soc - 0.55) ** 2

    def sic_carpani(self, T_C):
        return np.exp(self.Ea_R * (1.0 / (T_C + 273.15) - 1.0 / T_REF))

    def kapasite(self, T_C):
        return self.Q_carpan * self.Q_Ah * (1.0 - 0.0025 * (25.0 - T_C) if T_C < 25 else 1.0)

    def ocv(self, soc):
        return ocv(soc) + self.ocv_ofset + self.ocv_egim * (soc - 0.5)

    def simule(self, I, T_C=25.0, soc0=0.95, dt=1.0, soc_min=0.08, v_min=3.0):
        """I: hucre akimi [A] (desarj +). Gercek SOC ve terminal gerilimi dondurur."""
        n = len(I)
        Q = self.kapasite(T_C) * 3600.0
        kT = self.sic_carpani(T_C)
        soc, v1, v2, h = soc0, 0.0, 0.0, 0.0
        kt = kT ** self.tau_us
        a1, a2 = np.exp(-dt / (self.tau1 * kt)), np.exp(-dt / (self.tau2 * kt))
        S, V = np.empty(n), np.empty(n)
        for k in range(n):
            i = I[k]
            ks = self.soc_carpani(soc) * kT
            S[k] = soc
            V[k] = self.ocv(soc) + self.M_hist * h - self.R0 * ks * i - v1 - v2
            if soc < soc_min or V[k] < v_min:
                return S[:k], V[:k], k
            eta = 1.0 if i > 0 else self.eta_sarj
            soc -= eta * i * dt / Q
            v1 = a1 * v1 + self.R1 * ks * (1 - a1) * i
            v2 = a2 * v2 + self.R2 * ks * (1 - a2) * i
            e = np.exp(-abs(eta * i * self.gamma * dt / Q))
            h = e * h - (1 - e) * np.sign(i)
        return S, V, n


def olcum(I, V, sigma_I=0.02, sigma_V=0.005, ofset_I=0.0, seed=0):
    """Sensor gurultusu (+ akim ofseti) eklenmis olcumler."""
    rng = np.random.default_rng(seed)
    return (I + ofset_I + sigma_I * rng.standard_normal(len(I)),
            V + sigma_V * rng.standard_normal(len(V)))
