"""Cekis motoru modelleri: IPMSM, SPMSM ve asenkron motor (ASM).

Her motor ayni evirici sinirlari (Vdc, I_maks) altinda, sabit rejimde dq esdeger
devresiyle modellenir. Her (hiz, tork) noktasi icin kontrol serbestlik derecesi
(PMSM: d-ekseni akimi, ASM: rotor akisi) taranir ve akim/gerilim sinirlarini saglayan
en dusuk kayipli cozum secilir (kayip-minimizasyonlu kontrol). `kontrol="sistem"` amac
fonksiyonuna yaklasik evirici kaybini da ekler (motor + evirici toplam kaybi). `kontrol="klasik"`
secenegi PMSM icin MTPA + alan zayiflatma (en dusuk akim), ASM icin nominal aki +
1/w alan zayiflatma esdegerini verir.

Kayip bilesenleri:
    bakir   : 1.5 Rs |is|^2 (+ ASM rotor bakir kaybi)
    demir   : k_h f psi^2 + k_e f^2 psi^2 (stator aki halkalanmasi uzerinden)
    mekanik : k_f w + k_w w^3 (surtunme + ruzgar)
"""
from dataclasses import dataclass

import numpy as np

VDC = 350.0
V_MAKS = 0.95 * VDC / np.sqrt(3)     # SVPWM dogrusal bolge, %5 pay [V tepe]
I_MAKS = 450.0                       # [A tepe]
N_MAKS = 12000.0                     # [d/d]

K_H, K_E = 100.0, 0.85               # demir kaybi katsayilari (ayni sac malzeme)
K_F, K_W = 0.05, 1.7e-7              # mekanik kayip katsayilari
# evirici kaybinin akim tepe degerine bagli yaklasik ifadesi (Si IGBT, SVPWM, 10 kHz; m ve phi'ye
# duyarliligi %2'nin altinda): P_ev ~ EV_A*I + EV_B*I^2  -> "sistem" kontrolunun amac fonksiyonunda
EV_A, EV_B = 3.22, 1.13e-3


def mekanik_kayip(w):
    w = np.abs(w)
    return K_F * w + K_W * w ** 3


def demir_kaybi(we, psi):
    f = np.abs(we) / (2 * np.pi)
    return K_H * f * psi ** 2 + K_E * f ** 2 * psi ** 2


@dataclass
class PMSM:
    ad: str
    p: int
    Rs: float
    psi_m: float
    Ld: float
    Lq: float
    N: int = 500

    def _tarama(self):
        return np.linspace(-I_MAKS, 0.0, self.N)          # id adaylari

    def coz(self, w, T, kontrol="kayip_min"):
        """w [rad/s], T [Nm] (ayni boyutlu diziler). Kayip ve elektriksel buyuklukler."""
        w = np.atleast_1d(np.asarray(w, float))[:, None]
        T = np.atleast_1d(np.asarray(T, float))[:, None]
        we = self.p * w
        i_d = self._tarama()[None, :]
        i_q = T / (1.5 * self.p * (self.psi_m + (self.Ld - self.Lq) * i_d))
        I = np.hypot(i_d, i_q)
        vd = self.Rs * i_d - we * self.Lq * i_q
        vq = self.Rs * i_q + we * (self.Ld * i_d + self.psi_m)
        V = np.hypot(vd, vq)
        psi = np.hypot(self.psi_m + self.Ld * i_d, self.Lq * i_q)
        P_cu = 1.5 * self.Rs * I ** 2
        P_fe = demir_kaybi(we, psi)
        uygun = (I <= I_MAKS) & (V <= V_MAKS)
        amac = _amac(kontrol, P_cu + P_fe, I, I)
        amac = np.where(uygun, amac, np.inf)
        k = np.argmin(amac, axis=1)
        sec = lambda x: np.take_along_axis(np.broadcast_to(x, amac.shape), k[:, None], 1)[:, 0]
        r = {"uygun": np.isfinite(sec(amac)), "P_cu": sec(P_cu), "P_fe": sec(P_fe),
             "I": sec(I), "V": sec(V), "id": sec(i_d), "iq": sec(i_q),
             "phi": sec(np.arctan2(vq, vd) - np.arctan2(i_q, i_d)), "f": self.p * w[:, 0] / (2 * np.pi)}
        return _tamamla(r, w[:, 0], T[:, 0])


@dataclass
class ASM:
    ad: str
    p: int
    Rs: float
    Rr: float
    Lls: float
    Llr: float
    Lm: float
    psi_r_maks: float
    N: int = 400

    def coz(self, w, T, kontrol="kayip_min"):
        w = np.atleast_1d(np.asarray(w, float))[:, None]
        T = np.atleast_1d(np.asarray(T, float))[:, None]
        Ls, Lr = self.Lls + self.Lm, self.Llr + self.Lm
        sigma = 1 - self.Lm ** 2 / (Ls * Lr)
        psi_r = np.linspace(0.02, self.psi_r_maks, self.N)[None, :]
        i_ds = psi_r / self.Lm
        i_qs = T / (1.5 * self.p * self.Lm / Lr * psi_r)
        w_sl = self.Rr * self.Lm * i_qs / (Lr * psi_r)
        we = self.p * w + w_sl
        vd = self.Rs * i_ds - we * sigma * Ls * i_qs
        vq = self.Rs * i_qs + we * Ls * i_ds
        V = np.hypot(vd, vq)
        I = np.hypot(i_ds, i_qs)
        psi_s = np.hypot(Ls * i_ds, sigma * Ls * i_qs)
        P_cu = 1.5 * self.Rs * I ** 2 + 1.5 * self.Rr * (self.Lm / Lr * i_qs) ** 2
        P_fe = demir_kaybi(we, psi_s)
        uygun = (I <= I_MAKS) & (V <= V_MAKS)
        amac = _amac(kontrol, P_cu + P_fe, I, -psi_r)   # klasik: mumkun olan en yuksek aki
        amac = np.where(uygun, amac, np.inf)
        k = np.argmin(amac, axis=1)
        sec = lambda x: np.take_along_axis(np.broadcast_to(x, amac.shape), k[:, None], 1)[:, 0]
        r = {"uygun": np.isfinite(sec(amac)), "P_cu": sec(P_cu), "P_fe": sec(P_fe),
             "I": sec(I), "V": sec(V), "id": sec(i_ds), "iq": sec(i_qs), "psi_r": sec(psi_r),
             "phi": sec(np.arctan2(vq, vd) - np.arctan2(i_qs, i_ds)), "f": sec(we) / (2 * np.pi)}
        return _tamamla(r, w[:, 0], T[:, 0])


def _amac(kontrol, P_motor, I, klasik):
    if kontrol == "kayip_min":
        return P_motor
    if kontrol == "sistem":
        return P_motor + EV_A * I + EV_B * I ** 2
    return klasik + 0 * P_motor


def _tamamla(r, w, T):
    r["P_mek"] = mekanik_kayip(w)
    r["P_kayip"] = r["P_cu"] + r["P_fe"] + r["P_mek"]
    r["P_mil"] = T * w
    r["P_el"] = r["P_mil"] + r["P_kayip"]              # motor terminal gucu (generatorde negatif)
    r["m"] = r["V"] / (VDC / 2)
    r["phi"] = (r["phi"] + np.pi) % (2 * np.pi) - np.pi
    r["uygun"] &= np.abs(w) <= N_MAKS * np.pi / 30 + 1e-9
    return r


def zarf(motor, w, isaret=+1, T_ust=400.0, iter_=32):
    """Her hizda ulasilabilir en buyuk |T| (isaret=+1 motor, -1 generator), ikiye bolme ile."""
    w = np.atleast_1d(np.asarray(w, float))
    lo, hi = np.zeros_like(w), np.full_like(w, T_ust)
    for _ in range(iter_):
        orta = 0.5 * (lo + hi)
        ok = motor.coz(w, isaret * orta)["uygun"]
        lo, hi = np.where(ok, orta, lo), np.where(ok, hi, orta)
    return isaret * lo


IPMSM = PMSM("IPMSM", p=4, Rs=0.012, psi_m=0.0586, Ld=0.141e-3, Lq=0.352e-3)
SPMSM = PMSM("SPMSM", p=4, Rs=0.012, psi_m=0.0926, Ld=0.20e-3, Lq=0.20e-3)
ASM_ = ASM("ASM", p=2, Rs=0.008, Rr=0.006, Lls=0.06e-3, Llr=0.06e-3, Lm=1.5e-3, psi_r_maks=0.20)

MOTORLAR = [IPMSM, SPMSM, ASM_]
