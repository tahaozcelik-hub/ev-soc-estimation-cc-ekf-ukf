"""Iki seviyeli uc fazli eviricide iletim ve anahtarlama kayiplari.

Kayiplar, temel dalga periyodu boyunca gorev orani ve ani akim uzerinden sayisal
ortalama alinarak hesaplanir (anahtarlama dalgalanmasi ihmal). Kenetlenen
(gorev orani 0 veya 1) bacaklarda anahtarlama kaybi olusmaz.

Eleman parametreleri 750 V sinifi otomotiv guc modulleri icin TEMSILI degerlerdir
(Tj = 150 C). Yayin oncesi secilen modulun veri sayfasi degerleriyle degistirilmelidir.
"""
from dataclasses import dataclass

import numpy as np

from . import pwm


@dataclass
class Eleman:
    ad: str
    tip: str            # "IGBT" veya "MOSFET"
    V0: float           # IGBT: Vce0 [V]
    r: float            # IGBT: rce, MOSFET: Rds_on [ohm]
    Vf0: float          # diyot esik gerilimi [V]
    rf: float           # diyot direnci [ohm]
    Eon: float          # [J] @ V_ref, I_ref
    Eoff: float
    Err: float
    V_ref: float = 400.0
    I_ref: float = 450.0
    k_i: float = 1.0    # akim ussu
    k_v: float = 1.3    # gerilim ussu

    def E_anahtarlama(self, i, Vdc):
        """Bir anahtarlama periyodundaki (bir acma + bir kapama + bir toparlanma) enerji."""
        x = (np.abs(i) / self.I_ref)
        kv = (Vdc / self.V_ref) ** self.k_v
        return kv * ((self.Eon + self.Eoff) * x ** self.k_i + self.Err * x ** 0.6)


SI_IGBT = Eleman("Si IGBT", "IGBT", V0=0.75, r=1.05e-3, Vf0=0.85, rf=0.85e-3,
                 Eon=14e-3, Eoff=22e-3, Err=8e-3, k_i=1.0, k_v=1.3)
SIC_MOSFET = Eleman("SiC MOSFET", "MOSFET", V0=0.0, r=1.9e-3, Vf0=0.0, rf=1.9e-3,
                    Eon=8e-3, Eoff=3e-3, Err=0.6e-3, k_i=1.2, k_v=1.0)


def evirici_kaybi(I_tepe, m, phi, Vdc=350.0, fsw=10e3, eleman=SI_IGBT, yontem="SVPWM", N=360):
    """Uc faz evirici kayiplari [W].

    I_tepe : faz akimi tepe degeri [A]
    m      : modulasyon indeksi (Vtepe / (Vdc/2))
    phi    : akimin gerilime gore geri kalma acisi [rad] (generator modunda |phi| > 90)
    Donus: {'iletim', 'anahtarlama', 'toplam', 'anahtar', 'diyot'} (ayni boyutta diziler)
    """
    I_tepe, m, phi = np.broadcast_arrays(*(np.atleast_1d(np.asarray(x, float)) for x in (I_tepe, m, phi)))
    th = np.linspace(0, 2 * np.pi, N, endpoint=False)
    TH = th[None, :]
    d = pwm.gorev_oranlari(m.reshape(-1, 1), TH, yontem)[0]          # a fazi yeterli (simetri)
    i = I_tepe.reshape(-1, 1) * np.cos(TH - phi.reshape(-1, 1))
    ia = np.abs(i)
    if eleman.tip == "IGBT":
        d_ana = np.where(i >= 0, d, 1 - d)                             # akimi tasiyan IGBT gorevi
        P_s = d_ana * (eleman.V0 * ia + eleman.r * ia ** 2)
        P_d = (1 - d_ana) * (eleman.Vf0 * ia + eleman.rf * ia ** 2)
    else:                                                              # senkron dogrultma
        P_s = eleman.r * ia ** 2 * np.where(i >= 0, d, 1 - d)
        P_d = eleman.r * ia ** 2 * np.where(i >= 0, 1 - d, d)
    anahtarliyor = (d > 1e-9) & (d < 1 - 1e-9)
    P_sw = np.where(anahtarliyor, eleman.E_anahtarlama(i, Vdc) * fsw, 0.0)
    sonuc = {"iletim": 3 * (P_s + P_d).mean(1), "anahtarlama": 3 * P_sw.mean(1),
             "anahtar": 3 * P_s.mean(1), "diyot": 3 * P_d.mean(1)}
    sonuc["toplam"] = sonuc["iletim"] + sonuc["anahtarlama"]
    return {k: v.reshape(I_tepe.shape) for k, v in sonuc.items()}
