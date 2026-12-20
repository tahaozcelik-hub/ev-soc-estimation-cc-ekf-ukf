"""Li-ion (NMC, 21700, 5 Ah) hucre ve paket modelleri.

OCV egrisi ve esdeger devre parametreleri literatürdeki NMC hucreler icin tipik
degerlerdir (temsili); deneysel veri ile degistirilmesi onerilir.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

SOC_TABLO = np.array([0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.0])
OCV_TABLO = np.array([3.00, 3.25, 3.42, 3.51, 3.57, 3.61, 3.66, 3.71, 3.77, 3.85, 3.94, 4.02, 4.10, 4.14, 4.19])
_ocv = PchipInterpolator(SOC_TABLO, OCV_TABLO)
_docv = _ocv.derivative()


def ocv(soc):
    return _ocv(np.clip(soc, 0.0, 1.0))


def docv(soc):
    return _docv(np.clip(soc, 0.0, 1.0))


@dataclass
class Hucre:
    Q_Ah: float = 5.0
    R0: float = 0.022     # [ohm] 25 C, SOC=0.5
    R1: float = 0.012
    C1: float = 2500.0    # tau1 = 30 s
    R2: float = 0.010
    C2: float = 40000.0   # tau2 = 400 s
    eta: float = 0.995    # sarj Coulomb verimi


@dataclass
class Paket:
    ns: int = 96
    np_: int = 34
    hucre: Hucre = field(default_factory=Hucre)

    @property
    def Q_Ah(self):
        return self.np_ * self.hucre.Q_Ah

    @property
    def E_kWh(self):
        soc = np.linspace(0, 1, 201)
        return self.ns * self.Q_Ah * np.trapz(ocv(soc), soc) / 1e3

    @property
    def R(self):
        return self.ns * self.hucre.R0 / self.np_

    def akim(self, P, soc):
        """Terminal gucu P [W] (desarj pozitif) icin Rint modeliyle paket akimi [A]."""
        U = self.ns * ocv(soc)
        R = self.R
        disk = np.maximum(U ** 2 - 4 * R * P, 0.0)
        return (U - np.sqrt(disk)) / (2 * R)

    def surus(self, P_terminal, soc0=0.9, dt=1.0):
        """Terminal guc dizisi icin SOC, akim ve ic kayiplar (Rint)."""
        n = len(P_terminal)
        soc = np.empty(n + 1)
        soc[0] = soc0
        I = np.empty(n)
        for k in range(n):
            I[k] = self.akim(P_terminal[k], soc[k])
            eta = 1.0 if I[k] > 0 else self.hucre.eta
            soc[k + 1] = soc[k] - eta * I[k] * dt / (3600 * self.Q_Ah)
        P_ic = P_terminal + I ** 2 * self.R      # hucre icinden cekilen kimyasal guc
        return {"soc": soc[:-1], "I": I, "P_ic": P_ic, "P_kayip": I ** 2 * self.R}
