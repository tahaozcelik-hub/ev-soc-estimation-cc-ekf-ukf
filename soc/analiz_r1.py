"""Revizyon (R1) ek analizleri - Engineering Perspective hakem yorumlari.

  1) surus cevrimi istatistikleri ve arac enerji ozeti           (H1-8, H2)
  2) cevrime ozgu profiller: her cevrim ayri, RMSE/MAE           (H2)
  3) genisletilmis Monte Carlo: dusuk sicaklik, parametre
     uyumsuzlugu, hucreden hucreye degiskenlik, OCV belirsizligi,
     sicakliga bagli zaman sabitleri                             (H1-10, H1-13, H3-2, H3-3)
  4) S4 duyarlilik analizi: surec gurultusu q_v, q_soc, r          (H1-12, H3-4)
  5) baslangic hatasi taramasi ve yakinsama sureleri              (H1-15)
  6) toplu (lumped) isil kontrol: sabit sicaklik varsayimi         (H2)
  7) CC'de sarj Coulomb verimi etkisi                              (H1-14)
  8) islem sayisi (FLOP) karsilastirmasi                           (H3-5)

Calistirma: python analiz_r1.py   (sonuclar/r1_*.csv, sonuclar/r1_kayit.pkl)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

if not hasattr(np, "trapz"):          # NumPy 2: trapz -> trapezoid (ortak/ modulleri icin)
    np.trapz = np.trapezoid

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
sys.path.insert(0, str(KOK.parent))
from ortak import arac as arac_mod, batarya, cevrimler, motorlar, simulasyon  # noqa: E402
import analiz as A  # noqa: E402
import hucre_modeli as hm  # noqa: E402
import kestiriciler as ks  # noqa: E402

SONUC = KOK / "sonuclar"
YON = A.YONTEMLER
SOC0 = A.SOC0


# ------------------------------------------------------------------ yardimcilar
def profil(cevrim_listesi, bekleme=300, son_bekleme=900, hucre=A.HUCRE):
    paket = batarya.Paket()
    blok, ad = [], []
    for c in cevrim_listesi:
        s = simulasyon.surus(motorlar.IPMSM, c, paket=paket)
        blok += [s["bat"]["I"] / paket.np_, np.zeros(bekleme)]
        ad += [c["ad"]] * len(s["bat"]["I"]) + ["Bekleme"] * bekleme
    blok[-1] = np.zeros(son_bekleme)
    ad = ad[:-bekleme] + ["Bekleme"] * son_bekleme
    tek = np.concatenate(blok)
    tekrar = int(np.ceil(0.9 * hucre.Q_Ah * 3600 / max(tek.sum(), 1e-9))) + 1
    return np.tile(tek, tekrar), np.tile(np.array(ad), tekrar), tekrar


def calistir(is_):
    """Tek kosu (paralel). is_: dict(I, T_C, soc0_t, ofset, seed, hucre, mod, ek)"""
    h = is_["hucre"]
    soc_g, V_g, n = h.simule(is_["I"], T_C=is_["T_C"], soc0=is_.get("soc0", SOC0))
    I_o, V_o = hm.olcum(is_["I"][:n], V_g, ofset_I=is_["ofset"], seed=is_["seed"])
    S, sure = A.kestir_hepsi(I_o, V_o, is_["soc0_t"], is_["mod"])
    out = {"ek": is_["ek"], "olc": {y: A.olcutler(soc_g, S[y]) for y in YON}}
    if is_.get("seri"):
        out["seri"] = {"soc": soc_g, "S": S, "ad": is_.get("ad")}
    return out


def paralel(isler, w=6):
    with ProcessPoolExecutor(max_workers=w) as ex:
        return list(ex.map(calistir, isler, chunksize=1))


# ------------------------------------------------------------------ 1) cevrim istatistikleri
def cevrim_istatistik():
    satir = []
    for c in [cevrimler.nedc(), cevrimler.ftp75(), cevrimler.egimli_guzergah()]:
        o = cevrimler.ozet(c)
        s = simulasyon.surus(motorlar.IPMSM, c)
        e = simulasyon.enerji_ozeti(s)
        v = c["v"]
        hareket = v > 0.1
        Ih = s["bat"]["I"] / s["paket"].np_
        z = c.get("z", np.zeros_like(v))
        satir.append({
            "cevrim": c["ad"], "sure_s": o["sure_s"], "mesafe_km": o["mesafe_km"], "v_ort_kmh": o["v_ort_kmh"],
            "v_ort_hareket_kmh": 3.6 * v[hareket].mean(), "v_max_kmh": o["v_max_kmh"],
            "durus_orani": 1 - hareket.mean(), "a_max": o["a_max"], "d_max": o["d_max"],
            "egim_max_yuzde": 100 * np.tan(np.abs(c["egim"]).max()), "tirmanis_m": float(np.clip(np.diff(z), 0, None).sum()),
            "Wh_km": e["Wh_km"], "eta_motor": e["eta_motor_cevrim"], "eta_surucu": e["eta_surucu_cevrim"],
            "I_hucre_ort": float(Ih.mean()), "I_hucre_rms": float(np.sqrt(np.mean(Ih ** 2))),
            "I_hucre_max": float(Ih.max()), "I_hucre_min": float(Ih.min()),
            "P_dc_max_kW": float(s["P_dc"].max() / 1e3), "P_dc_min_kW": float(s["P_dc"].min() / 1e3),
            "rejen_payi": e["E_rejen_dc"] / max(e["E_dc_net"] + e["E_rejen_dc"], 1e-9),
        })
    df = pd.DataFrame(satir)
    a, p = arac_mod.Arac(), batarya.Paket()
    arac = {k: getattr(a, k) for k in a.__dataclass_fields__}
    arac.update({"paket_ns": p.ns, "paket_np": p.np_, "paket_Q_Ah": p.Q_Ah, "paket_E_kWh": p.E_kWh,
                 "paket_V_nom": p.ns * float(np.mean(batarya.ocv(np.linspace(0, 1, 201)))),
                 "paket_R_ohm": p.R, "VDC": motorlar.VDC})
    return df, arac


# ------------------------------------------------------------------ 6) isil kontrol
def isil_kontrol(I, T_C, hucre=A.HUCRE, h=10.0, m=0.069, cp=1000.0, D=0.021, L=0.070):
    """Toplu isil model: m cp dT/dt = I^2 R_toplam(T,SOC) - h A (T - T_ort); ic direnc sicakliga bagli."""
    Aalan = np.pi * D * L + 2 * np.pi * (D / 2) ** 2
    T = T_C
    soc = SOC0
    Q = hucre.kapasite(T_C) * 3600
    Ts = np.empty(len(I))
    for k, i in enumerate(I):
        R = (hucre.R0 + hucre.R1 + hucre.R2) * hucre.soc_carpani(soc) * hucre.sic_carpani(T)
        T += (i * i * R - h * Aalan * (T - T_C)) / (m * cp)
        soc -= i / Q
        Ts[k] = T
        if soc < 0.08:
            break
    Ts = Ts[:k + 1]
    return {"T_ort": T_C, "dT_ort": float(Ts.mean() - T_C), "dT_max": float(Ts.max() - T_C), "hA": h * Aalan}


# ------------------------------------------------------------------ 8) islem sayilari
def islem_sayisi(n, yontem):
    """Adim basina carpma/bolme (M), toplama/cikarma (A), karekok ve OCV/dOCV tablo degerlendirmesi sayisi.
    n: durum boyutu. Diyagonal A matrisi kullanilir; P tam (simetri kullanilmadan) guncellenir.
    EKF : tahmin x (2n M, n A), P (2n^2 M, n A); y_hat (1 M, n A); yenilik (1 A); PH (n^2 M, n(n-1) A);
          S = H PH + R (n M, n A); K (n+1 M); x (n M, n A); P - K PH^T (n^2 M, n^2 A)
    UKF : (L+lam)P (L^2 M); Cholesky L=3 (7 M, 4 A, 3 sqrt); sigma (2L^2 A); Y_i ((2L+1) OCV, 1 M, (2L+1)L A);
          ortalama ((2L+1) M, 2L A); dY, dX ((2L+1)(L+1) A); Pyy (2(2L+1) M, 2L+1 A); Pxy ((2L+1)(L+1) M,
          2L^2 A); K (L M); x (L M, L+1 A); P - K K^T Pyy (L^2+L M, L^2 A); simetri (L^2 M, L^2 A); tahmin (EKF gibi)
    """
    if yontem == "CC":
        return {"M": 1, "A": 1, "sqrt": 0, "OCV": 0}
    if yontem.startswith("EKF"):
        return {"M": 4 * n * n + 5 * n + 2, "A": 2 * n * n + 5 * n + 1, "sqrt": 0, "OCV": 2}
    L, s = n, 2 * n + 1
    assert L == 3
    M = L * L + 7 + 1 + s + 2 * s + s * (L + 1) + L + L + (L * L + L) + L * L + (2 * L + 2 * L * L)
    A = 4 + 2 * L * L + s * L + 2 * L + s * (L + 1) + s + 2 * L * L + (L + 1) + L * L + L * L + 2 * L
    return {"M": M, "A": A, "sqrt": L, "OCV": s}


def yakinsama_yuk():
    """Baslangic hatasi taramasi, kestirici surus sirasinda (yuk altinda) baslatilir: S1 profilinde gercek SOC
    %60'in altina indigi ilk anda |I| > 1 A olan ornek. Hata +-5..+-30 puan; oturma suresi (+-2 bandinda kalis)."""
    MOD = A.parametre_tanila(25.0)[0]
    I, _ = A.surus_akim_profili()
    soc_g, V_g, n = A.HUCRE.simule(I, T_C=25.0, soc0=SOC0)
    I_o, V_o = hm.olcum(I[:n], V_g, seed=11)
    k0 = int(np.flatnonzero((soc_g <= 0.60) & (np.abs(I[:n]) > 1.0))[0])
    sl = slice(k0, n)
    tar, kay = [], {}
    for e0 in [-30, -20, -10, -5, 5, 10, 20, 30]:
        S, _ = A.kestir_hepsi(I_o[sl], V_o[sl], soc_g[k0] + e0 / 100, MOD)
        for y in YON[1:]:
            e = 100 * (S[y] - soc_g[sl])
            icerde = np.abs(e) <= 2.0
            disarda = np.where(~icerde[:3600])[0]
            tar.append({"e0": e0, "yontem": y, "ilk_giris_s": int(np.argmax(icerde)) if icerde.any() else np.nan,
                        "oturma_s": int(disarda[-1] + 1) if len(disarda) else 0})
            if e0 in (-20, 20):
                kay[(e0, y)] = e[:900]
    df = pd.DataFrame(tar)
    df.to_csv(SONUC / "r1_yakinsama_yuk.csv", index=False)
    pd.to_pickle({"k0": k0, "soc0": float(soc_g[k0]), "I0": float(I[k0]), "seri": kay}, SONUC / "r1_yakinsama_yuk.pkl")
    print("baslangic: t=%d s, SOC=%.3f, I=%.2f A" % (k0, soc_g[k0], I[k0]))
    print(df.pivot_table(index="e0", columns="yontem", values=["ilk_giris_s", "oturma_s"]))


# ------------------------------------------------------------------ ana akis
def main():
    kayit = {}
    MOD = {25: A.parametre_tanila(25.0)[0], 5: A.parametre_tanila(5.0)[0]}

    # 1) istatistikler
    ist, arac = cevrim_istatistik()
    ist.round(4).to_csv(SONUC / "r1_cevrim_istatistik.csv", index=False)
    (SONUC / "r1_arac_parametreleri.json").write_text(json.dumps(arac, indent=2, default=float), encoding="utf-8")
    print(ist.round(2).to_string())
    I, ad = A.surus_akim_profili()
    kayit["profil_ad"] = ad
    # karma profildeki cevrim tekrari
    print("karma profil:", len(I), "s;", {k: int(v) for k, v in zip(*np.unique(ad, return_counts=True))})

    # 2) cevrime ozgu profiller
    isler = []
    cev = {"NEDC": cevrimler.nedc(), "FTP-75": cevrimler.ftp75(), "Hilly": cevrimler.egimli_guzergah()}
    tekrar = {}
    for cad, c in cev.items():
        Ic, adc, tk = profil([c])
        tekrar[cad] = tk
        for sn, p in A.SENARYOLAR.items():
            isler.append({"I": Ic, "T_C": p["T_C"], "soc0_t": p["soc0_tahmin"], "ofset": p["ofset"], "seed": 11,
                          "hucre": A.HUCRE, "mod": MOD[p["param"]], "ek": {"cevrim": cad, "senaryo": sn},
                          "seri": sn == "S1 Nominal"})
    print("cevrim tekrari:", tekrar)
    sonuc = paralel(isler)
    satir = []
    for r in sonuc:
        for y, o in r["olc"].items():
            satir.append({**r["ek"], "yontem": y, **o})
        if "seri" in r:
            kayit[("cevrim", r["ek"]["cevrim"])] = r["seri"]
    df_c = pd.DataFrame(satir)
    df_c.round(4).to_csv(SONUC / "r1_cevrim_sonuclari.csv", index=False)
    pd.set_option("display.width", 220)
    print(df_c.pivot_table(index=["senaryo", "cevrim"], columns="yontem", values="RMSE").round(2))
    print(df_c.pivot_table(index=["senaryo", "cevrim"], columns="yontem", values="MAE").round(2))

    # 3) genisletilmis Monte Carlo
    hucre_tT = hm.ReferansHucre(tau_us=1.0)
    A_HUCRE = A.HUCRE
    A.HUCRE = hucre_tT
    MOD5_tT = A.parametre_tanila(5.0)[0]             # tau(T) iceren hucreyle 5 C tanilamasi
    A.HUCRE = A_HUCRE
    rng = np.random.default_rng(2026)
    setler = {"MC1 25 C nominal": dict(T=25.0, mod=MOD[25], degis=False, tauT=0.0),
              "MC2 25 C + cell var.": dict(T=25.0, mod=MOD[25], degis=True, tauT=0.0),
              "MC3 5 C, 5 C par. + var.": dict(T=5.0, mod=MOD5_tT, degis=True, tauT=1.0),
              "MC4 5 C, 25 C par. + var.": dict(T=5.0, mod=MOD[25], degis=True, tauT=1.0)}
    isler = []
    for sn, p in setler.items():
        r = np.random.default_rng(2026)                   # her sette ayni rastgele baslangic hatasi/ofset dizisi
        for j in range(30):
            soc0_t = SOC0 + r.uniform(-0.25, 0.05)
            of = r.normal(0, 0.02)
            h = hm.ReferansHucre(tau_us=p["tauT"])
            if p["degis"]:
                g = np.random.default_rng(5000 + j)
                h = hm.ReferansHucre(Q_carpan=1 + 0.02 * g.standard_normal(),
                                     R0=0.022 * (1 + 0.08 * g.standard_normal()),
                                     R1=0.012 * (1 + 0.08 * g.standard_normal()),
                                     R2=0.010 * (1 + 0.08 * g.standard_normal()),
                                     tau1=30 * (1 + 0.10 * g.standard_normal()),
                                     tau2=400 * (1 + 0.10 * g.standard_normal()),
                                     M_hist=0.012 * (1 + 0.2 * g.standard_normal()),
                                     ocv_ofset=0.005 * g.standard_normal(), ocv_egim=0.010 * g.standard_normal(),
                                     tau_us=p["tauT"])
            isler.append({"I": I, "T_C": p["T"], "soc0_t": soc0_t, "ofset": of, "seed": 1000 + j, "hucre": h,
                          "mod": p["mod"], "ek": {"set": sn, "kosu": j, "soc0_hata": 100 * (soc0_t - SOC0),
                                                  "ofset_mA": 1e3 * of}})
    sonuc = paralel(isler)
    mc = [{**r["ek"], "yontem": y, **o} for r in sonuc for y, o in r["olc"].items()]
    df_mc = pd.DataFrame(mc)
    df_mc.round(4).to_csv(SONUC / "r1_monte_carlo.csv", index=False)
    print(df_mc.groupby(["set", "yontem"]).RMSE.agg(["mean", "std", "min", "max"]).round(2))
    print(df_mc.groupby(["set", "yontem"]).MaksHata.mean().round(2).unstack())

    # 4) S4 duyarlilik (surec gurultusu)
    soc_g, V_g, n = A.HUCRE.simule(I, T_C=5.0, soc0=SOC0)
    I_o, V_o = hm.olcum(I[:n], V_g, seed=11)
    soc_1, V_1, n1 = A.HUCRE.simule(I, T_C=25.0, soc0=SOC0)
    I_1, V_1o = hm.olcum(I[:n1], V_1, seed=11)
    soc_k, V_k, nk = A.HUCRE.simule(I, T_C=5.0, soc0=SOC0)
    duy = []
    for qv in [1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4]:
        for sn, (sg, Io, Vo, mod) in {"S1": (soc_1, I_1, V_1o, MOD[25]), "S4": (soc_g, I_o, V_o, MOD[25]),
                                      "S4K": (soc_k, I_o, V_o, MOD[5])}.items():
            for y, f, m in (("EKF-1RC", ks.ekf, mod[1]), ("EKF-2RC", ks.ekf, mod[2]), ("UKF-2RC", ks.ukf, mod[2])):
                S, _ = f(Io, Vo, m, SOC0, q_v=qv)
                duy.append({"param": "q_v", "deger": qv, "senaryo": sn, "yontem": y, **A.olcutler(sg, S)})
    for nm, vals in (("q_soc", [1e-8, 1e-7, 1e-6, 1e-5]), ("r", [1e-4, 1e-3, 1e-2])):
        for v in vals:
            for y, f, m in (("EKF-1RC", ks.ekf, MOD[25][1]), ("EKF-2RC", ks.ekf, MOD[25][2]),
                            ("UKF-2RC", ks.ukf, MOD[25][2])):
                S, _ = f(I_o, V_o, m, SOC0, **{nm: v})
                duy.append({"param": nm, "deger": v, "senaryo": "S4", "yontem": y, **A.olcutler(soc_g, S)})
    df_d = pd.DataFrame(duy)
    df_d.round({"RMSE": 4, "MAE": 4, "MaksHata": 4}).to_csv(SONUC / "r1_duyarlilik.csv", index=False)
    print(df_d.pivot_table(index=["param", "deger"], columns=["senaryo", "yontem"], values="RMSE").round(2))
    # durum gecmisi (S4, EKF-2RC, nominal ayar) - SOC ile v2 arasindaki korelasyon
    m = MOD[25][2]
    x, P, Qn, R = ks._ayar(m, SOC0, 0.04, 1e-6, 1e-6, 1e-3)
    X, C = np.empty((n, 3)), np.empty(n)
    Hv = -np.ones(2)
    for k in range(n):
        H = np.concatenate([[m.docv_f(x[0])], Hv])
        PH = P @ H
        K = PH / (H @ PH + R)
        x = x + K * (V_o[k] - m.h(x, I_o[k]))
        x[0] = min(max(x[0], 0.0), 1.0)
        P = P - np.outer(K, PH)
        X[k], C[k] = x, P[0, 2] / np.sqrt(P[0, 0] * P[2, 2])
        x = m.f(x, I_o[k])
        P = m.A @ P @ m.A.T + Qn
    # gercek hucrede v2'nin alabilecegi azami deger (5 C, SOC carpani dahil) ~ R2 kT f(z) I
    kayit["S4_durum"] = {"soc": soc_g, "X": X, "korelasyon": C, "I": I[:n],
                         "v2_gercek_ust": float(A.HUCRE.R2 * A.HUCRE.sic_carpani(5.0) * 1.2 * np.abs(I[:n]).max())}
    print("S4 EKF-2RC: |v2| maks %.0f mV, korelasyon medyan %.2f, gercek v2 ust sinir ~%.0f mV" %
          (1e3 * np.abs(X[:, 2]).max(), np.median(C[300:]), 1e3 * kayit["S4_durum"]["v2_gercek_ust"]))

    # 5) baslangic hatasi taramasi (gercek SOC %60'tan baslar, 25 C)
    tar = []
    soc_t, V_t, nt = A.HUCRE.simule(I, T_C=25.0, soc0=0.60)
    I_t, V_to = hm.olcum(I[:nt], V_t, seed=11)
    for e0 in [-30, -20, -10, -5, 5, 10, 20, 30]:
        S, _ = A.kestir_hepsi(I_t, V_to, 0.60 + e0 / 100, MOD[25])
        for y in YON[1:]:
            e = 100 * (S[y] - soc_t)
            icerde = np.abs(e) <= 2.0
            ilk = int(np.argmax(icerde)) if icerde.any() else np.nan
            # oturma: |e| <= 2 bandindan bir daha cikmadigi ilk an (ilk 1 saat icinde)
            disarda = np.where(~icerde[:3600])[0]
            otur = int(disarda[-1] + 1) if len(disarda) else 0
            tar.append({"e0": e0, "yontem": y, "ilk_giris_s": ilk, "oturma_s": otur,
                        "RMSE": A.olcutler(soc_t, S[y])["RMSE"]})
            if e0 in (-20, 20):
                kayit[("tarama", e0, y)] = e[:600]
    df_t = pd.DataFrame(tar)
    df_t.to_csv(SONUC / "r1_yakinsama.csv", index=False)
    print(df_t.pivot_table(index="e0", columns="yontem", values=["ilk_giris_s", "oturma_s"]))

    # 6) isil kontrol
    isil = [isil_kontrol(I, T, h=h) | {"h": h} for T in (25.0, 5.0) for h in (5.0, 10.0, 25.0)]
    pd.DataFrame(isil).round(3).to_csv(SONUC / "r1_isil.csv", index=False)
    print(pd.DataFrame(isil).round(2))

    # 7) CC Coulomb verimi
    I_o1, _ = hm.olcum(I[:n1], V_1, seed=11)
    cc = []
    for eta in (1.0, 0.995):
        S = ks.coulomb_sayma(I_o1, SOC0, Q_Ah=MOD[25][1].Q / 3600, eta_sarj=eta)
        cc.append({"eta": eta, **A.olcutler(soc_1, S)})
    pd.DataFrame(cc).round(4).to_csv(SONUC / "r1_cc_verim.csv", index=False)
    print(pd.DataFrame(cc))
    sarj = -I[:n1][I[:n1] < 0].sum() / 3600
    print("S1 profilde toplam sarj (rejeneratif) yuku: %.3f Ah (%.1f %% of Q)" % (sarj, 100 * sarj / 5))

    # 8) islem sayilari
    fl = pd.DataFrame([{"yontem": y, **islem_sayisi(nn, y)} for y, nn in
                       (("CC", 1), ("EKF-1RC", 2), ("EKF-2RC", 3), ("UKF-2RC", 3))])
    fl.to_csv(SONUC / "r1_islem_sayisi.csv", index=False)
    print(fl)
    pd.to_pickle(kayit, SONUC / "r1_kayit.pkl")


if __name__ == "__main__":
    if "yakinsama" in sys.argv[1:]:
        yakinsama_yuk()
    elif "islem" in sys.argv[1:]:
        pd.DataFrame([{"yontem": y, **islem_sayisi(nn, y)} for y, nn in
                      (("CC", 1), ("EKF-1RC", 2), ("EKF-2RC", 3), ("UKF-2RC", 3))]).to_csv(
            SONUC / "r1_islem_sayisi.csv", index=False)
    else:
        main()
