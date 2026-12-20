"""Yayin 2: Elektrikli arac surus profilleri altinda Coulomb sayma, EKF ve UKF tabanli
SOC kestiriminin karsilastirilmasi.

Calistirma:  python analiz.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
sys.path.insert(0, str(KOK.parent))
from ortak import batarya, cevrimler, motorlar, simulasyon  # noqa: E402
from ortak.cizim import KATEGORIK, IKINCIL, kaydet, plt  # noqa: E402
import hucre_modeli as hm  # noqa: E402
import kestiriciler as ks  # noqa: E402
import tanilama  # noqa: E402

SEKIL, SONUC = KOK / "sekiller", KOK / "sonuclar"
SONUC.mkdir(exist_ok=True)
HUCRE = hm.ReferansHucre()
YONTEMLER = ["CC", "EKF-1RC", "EKF-2RC", "UKF-2RC"]
RENK = dict(zip(YONTEMLER, KATEGORIK))
SOC0 = 0.95


# ------------------------------------------------------------------ akim profili
def surus_akim_profili():
    """Arac simulasyonundan (IPMSM, 60 kWh paket) hucre akimi; cevrimler + park beklemeleri."""
    paket = batarya.Paket()
    parcalar, etiket = [], []
    for c in [cevrimler.ftp75(), cevrimler.egimli_guzergah(), cevrimler.nedc()]:
        s = simulasyon.surus(motorlar.IPMSM, c, paket=paket)
        parcalar.append(s["bat"]["I"] / paket.np_)
        etiket.append(c["ad"])
    blok, ad = [], []
    for p, e in zip(parcalar, etiket):
        blok += [p, np.zeros(300)]
        ad += [e] * len(p) + ["Bekleme"] * 300
    blok[-1] = np.zeros(900)
    ad = ad[:-300] + ["Bekleme"] * 900
    tek = np.concatenate(blok)
    tekrar = int(np.ceil(0.9 * HUCRE.Q_Ah * 3600 / max(tek.sum(), 1e-9))) + 1
    return np.tile(tek, tekrar), np.tile(np.array(ad), tekrar)


# ------------------------------------------------------------------ olcutler
def olcutler(soc_gercek, soc_kest, gecis=300):
    """Hata olcutleri [% puan]; ilk 300 s (gecis) RMSE/MAE/maks. hataya katilmaz.
    Yakinsama: hatanin +-2 puan bandina ilk girdigi an [s]."""
    e = 100 * (soc_kest - soc_gercek)
    son = e[gecis:]
    icerde = np.where(np.abs(e) <= 2.0)[0]
    return {"RMSE": float(np.sqrt(np.mean(son ** 2))), "MAE": float(np.mean(np.abs(son))),
            "MaksHata": float(np.max(np.abs(son))), "SonHata": float(e[-1]),
            "Yakinsama_s": float(icerde[0]) if len(icerde) else np.nan}


def kestir_hepsi(I_olc, V_olc, soc0_tahmin, modeller):
    S, sure = {}, {}
    S["CC"] = ks.coulomb_sayma(I_olc, soc0_tahmin, Q_Ah=modeller[1].Q / 3600)
    sure["CC"] = 0.0
    S["EKF-1RC"], sure["EKF-1RC"] = ks.ekf(I_olc, V_olc, modeller[1], soc0_tahmin)
    S["EKF-2RC"], sure["EKF-2RC"] = ks.ekf(I_olc, V_olc, modeller[2], soc0_tahmin)
    S["UKF-2RC"], sure["UKF-2RC"] = ks.ukf(I_olc, V_olc, modeller[2], soc0_tahmin)
    return S, sure


# param: kestiricilerin kullandigi parametre seti (tanilama sicakligi)
SENARYOLAR = {
    "S1 Nominal": dict(T_C=25.0, soc0_tahmin=SOC0, ofset=0.0, param=25),
    "S2 Baslangic hatasi": dict(T_C=25.0, soc0_tahmin=SOC0 - 0.20, ofset=0.0, param=25),
    "S3 Akim ofseti": dict(T_C=25.0, soc0_tahmin=SOC0, ofset=0.05, param=25),
    "S4 Dusuk sicaklik": dict(T_C=5.0, soc0_tahmin=SOC0, ofset=0.0, param=25),
    "S4K Sicaklik kompanzasyonlu": dict(T_C=5.0, soc0_tahmin=SOC0, ofset=0.0, param=5),
    "S5 Birlesik": dict(T_C=5.0, soc0_tahmin=SOC0 - 0.20, ofset=0.05, param=5),
}


def parametre_tanila(T_C):
    """HPPC (T_C sicakliginda) -> 1RC/2RC sabit parametre seti (SOC %15-95 medyani)."""
    I_h = tanilama.hppc_profili()
    soc_h, V_h, _ = HUCRE.simule(I_h, T_C=T_C, soc0=1.0, soc_min=-1, v_min=0)
    I_hm, V_hm = hm.olcum(I_h, V_h, seed=100)
    # laboratuvarda SOC, ilgili sicakliktaki kapasite testine gore bilinir
    tan = {n: pd.DataFrame(tanilama.tanila(I_hm, V_hm, soc_h, n)) for n in (1, 2)}
    sec = lambda d: d[(d.soc > 0.15) & (d.soc < 0.95)].median(numeric_only=True)
    p1, p2 = sec(tan[1]), sec(tan[2])
    Q = HUCRE.kapasite(T_C)
    modeller = {1: ks.ECM(p1.R0, [p1.R1], [p1.tau1], Q_Ah=Q),
                2: ks.ECM(p2.R0, [p2.R1, p2.R2], [p2.tau1, p2.tau2], Q_Ah=Q)}
    return modeller, tan, (I_h, V_h, soc_h), {"1RC": p1.to_dict(), "2RC": p2.to_dict(), "Q_Ah": Q}


def main():
    # 1) HPPC + parametre tanilama (25 C ve 5 C)
    MOD, param = {}, {"referans": {k: getattr(HUCRE, k) for k in HUCRE.__dataclass_fields__},
                      "Q_soc": 1e-6, "Q_v": 1e-6, "R": 1e-3}
    for T_C in (25, 5):
        MOD[T_C], tan_T, hppc_T, param[f"{T_C}C"] = parametre_tanila(float(T_C))
        for n, d in tan_T.items():
            d.round(5).to_csv(SONUC / f"tablo_tanilama_{n}rc_{T_C}C.csv", index=False)
        if T_C == 25:
            tan, (I_h, V_h, soc_h) = tan_T, hppc_T
        print(f"{T_C} C:", json.dumps(param[f"{T_C}C"], default=float))
    (SONUC / "kestirici_parametreleri.json").write_text(json.dumps(param, indent=2), encoding="utf-8")
    modeller = MOD[25]

    # 2) surus akim profili
    I, ad = surus_akim_profili()
    print("Profil: %d s, ort |I| %.2f A, tepe desarj %.1f A, tepe sarj %.1f A" %
          (len(I), np.abs(I).mean(), I.max(), -I.min()))

    # 3) senaryolar
    satir, kayit = [], {}
    for sn, p in SENARYOLAR.items():
        soc_g, V_g, n = HUCRE.simule(I, T_C=p["T_C"], soc0=SOC0)
        Ig = I[:n]
        I_o, V_o = hm.olcum(Ig, V_g, ofset_I=p["ofset"], seed=11)   # ayarlamada seed=1 kullanildi
        S, sure = kestir_hepsi(I_o, V_o, p["soc0_tahmin"], MOD[p["param"]])
        kayit[sn] = {"t": np.arange(n), "soc": soc_g, "V": V_g, "I": Ig, "S": S}
        for y in YONTEMLER:
            satir.append({"senaryo": sn, "yontem": y, **olcutler(soc_g, S[y]), "sure_us": 1e6 * sure[y]})
        print(sn, "sure %d s, SOC %.3f->%.3f" % (n, soc_g[0], soc_g[-1]))
    df = pd.DataFrame(satir)
    df.round(3).to_csv(SONUC / "tablo_senaryo_sonuclari.csv", index=False)

    # 4) Monte Carlo: rastgele gurultu + baslangic hatasi (-0.25..+0.05), 25 C
    soc_g, V_g, n = HUCRE.simule(I, T_C=25.0, soc0=SOC0)
    rng = np.random.default_rng(2026)
    mc = []
    for j in range(30):
        soc0_t = SOC0 + rng.uniform(-0.25, 0.05)
        I_o, V_o = hm.olcum(I[:n], V_g, ofset_I=rng.normal(0, 0.02), seed=1000 + j)
        S, _ = kestir_hepsi(I_o, V_o, soc0_t, modeller)
        for y in YONTEMLER:
            mc.append({"kosu": j, "yontem": y, "soc0_hata": 100 * (soc0_t - SOC0), **olcutler(soc_g, S[y])})
    df_mc = pd.DataFrame(mc)
    df_mc.round(4).to_csv(SONUC / "tablo_monte_carlo.csv", index=False)

    # 5) sekiller
    sekil_profil(kayit["S1 Nominal"], ad)
    sekil_tanilama(I_h, V_h, soc_h, tan, modeller)
    sekil_senaryo(kayit["S2 Baslangic hatasi"], "sekil3_baslangic_hatasi", zoom=120)
    sekil_hata_coklu(kayit)
    sekil_rmse(df)
    sekil_mc(df_mc)

    pd.set_option("display.width", 200)
    print(df.pivot_table(index="senaryo", columns="yontem", values="RMSE").round(2))
    print(df.pivot_table(index="senaryo", columns="yontem", values="MaksHata").round(2))
    print(df.groupby("yontem").sure_us.mean().round(1))
    print(df_mc.groupby("yontem")[["RMSE", "MaksHata", "Yakinsama_s"]].describe().round(2).T)


# ------------------------------------------------------------------ sekiller
def sekil_profil(k, ad):
    t = k["t"] / 3600
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 4.6), sharex=True)
    ax[0].plot(t, k["I"], lw=0.4, color=KATEGORIK[0])
    ax[0].set_ylabel("Hücre akımı [A]")
    ax[1].plot(t, k["V"], lw=0.4, color=KATEGORIK[0])
    ax[1].set_ylabel("Uç gerilimi [V]")
    ax[2].plot(t, 100 * k["soc"], color=KATEGORIK[0])
    ax[2].set_ylabel("SOC [%]")
    ax[2].set_xlabel("Zaman [h]")
    for a, h in zip(ax, "abc"):
        a.set_title(f"({h})", loc="left")
    fig.tight_layout()
    kaydet(fig, SEKIL, "sekil1_akim_gerilim_soc_profili")


def sekil_tanilama(I, V, soc, tan, modeller):
    b = 1800 + 3180 * 4            # ~%55 SOC blogu
    sl = slice(b - 20, b + 700)
    t = np.arange(sl.stop - sl.start)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax[0].plot(t, V[sl], color="#0b0b0b", lw=1.6, label="Referans hücre")
    for n, r in ((1, KATEGORIK[1]), (2, KATEGORIK[0])):
        d = tan[n].iloc[4]
        th = [d.R0] + sum(([d[f"R{j+1}"], d[f"tau{j+1}"]] for j in range(n)), [])
        v = tanilama._model_gerilim(th, I[b - 20:b + 3180], soc[b - 20:b + 3180], n)[: len(t)]
        ax[0].plot(t, v, color=r, lw=1.0, ls="--", label=f"{n}RC model")
    ax[0].set(xlabel="Zaman [s]", ylabel="Gerilim [V]")
    ax[0].legend()
    for n, (r, mk) in ((1, (KATEGORIK[1], "s")), (2, (KATEGORIK[0], "o"))):
        ax[1].plot(100 * tan[n].soc, 1e3 * tan[n].R0, marker=mk, ms=3.5, color=r, label=f"R0 ({n}RC)")
    s = np.linspace(0.1, 1, 50)
    ax[1].plot(100 * s, 1e3 * HUCRE.R0 * HUCRE.soc_carpani(s), color=IKINCIL, lw=1, ls=":", label="R0 gerçek")
    ax[1].set(xlabel="SOC [%]", ylabel="R0 [mΩ]")
    ax[1].legend()
    for a, h in zip(ax, "ab"):
        a.set_title(f"({h})", loc="left")
    fig.tight_layout()
    kaydet(fig, SEKIL, "sekil2_hppc_tanilama")


def sekil_senaryo(k, ad, zoom):
    t = k["t"] / 3600
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].plot(t, 100 * k["soc"], color="#0b0b0b", lw=1.8, label="Gerçek")
    for y in YONTEMLER:
        ax[0].plot(t, 100 * k["S"][y], color=RENK[y], lw=1.0, label=y)
    ax[0].set(xlabel="Zaman [h]", ylabel="SOC [%]")
    ax[0].legend(fontsize=6.5)
    z = slice(0, zoom)
    for y in YONTEMLER:
        ax[1].plot(k["t"][z], 100 * (k["S"][y][z] - k["soc"][z]), color=RENK[y], lw=1.0, label=y)
    ax[1].axhspan(-2, 2, color="#e9e8e4", lw=0)
    ax[1].set(xlabel="Zaman [s]", ylabel="SOC hatası [% puan]")
    for a, h in zip(ax, "ab"):
        a.set_title(f"({h})", loc="left")
    fig.tight_layout()
    kaydet(fig, SEKIL, ad)


def sekil_hata_coklu(kayit):
    baslik = {"S3 Akim ofseti": "Akım ofseti", "S4 Dusuk sicaklik": "5 °C, 25 °C par.",
              "S4K Sicaklik kompanzasyonlu": "5 °C, 5 °C par.", "S5 Birlesik": "Birleşik"}
    sn = list(baslik)
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=True)
    for a, s, h in zip(ax, sn, "abcd"):
        k = kayit[s]
        for y in YONTEMLER:
            a.plot(k["t"] / 3600, 100 * (k["S"][y] - k["soc"]), color=RENK[y], lw=0.9, label=y)
        a.axhspan(-2, 2, color="#e9e8e4", lw=0)
        a.set_title(f"({h}) {baslik[s]}", loc="left")
        a.set_xlabel("Zaman [h]")
    ax[0].set_ylabel("SOC hatası [% puan]")
    ax[0].set_ylim(-12, 12)
    ax[0].legend(fontsize=6.5)
    kaydet(fig, SEKIL, "sekil4_hata_senaryolar")


def sekil_rmse(df):
    sn = list(SENARYOLAR)
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    w = 0.2
    for j, y in enumerate(YONTEMLER):
        d = df[df.yontem == y].set_index("senaryo").loc[sn]
        x = np.arange(len(sn)) + (j - 1.5) * w
        ax.bar(x, d.RMSE, width=w - 0.02, color=RENK[y], label=y, edgecolor="white", lw=0.5)
    ax.set_xticks(range(len(sn)), ["S1\nNominal", "S2\nBaşl. hatası", "S3\nAkım ofseti",
                                   "S4\n5 °C, 25 °C par.", "S4K\n5 °C, 5 °C par.", "S5\nBirleşik"])
    ax.set_ylabel("RMSE [% puan]")
    ax.set_yscale("log")
    ax.legend(ncol=4, loc="upper left")
    ax.grid(axis="x", visible=False)
    kaydet(fig, SEKIL, "sekil5_rmse_senaryolar")


def sekil_mc(df_mc):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    veri = [df_mc[df_mc.yontem == y].RMSE.values for y in YONTEMLER]
    bp = ax[0].boxplot(veri, tick_labels=YONTEMLER, patch_artist=True, widths=0.55,
                       medianprops=dict(color="#0b0b0b"))
    for p, y in zip(bp["boxes"], YONTEMLER):
        p.set_facecolor(RENK[y])
        p.set_alpha(0.8)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("RMSE [% puan]")
    for y, mk in zip(YONTEMLER, "osD^"):
        d = df_mc[df_mc.yontem == y]
        ax[1].scatter(d.soc0_hata, d.RMSE, s=12, marker=mk, color=RENK[y], label=y)
    ax[1].set(xlabel="Başlangıç SOC hatası [% puan]", ylabel="RMSE [% puan]", yscale="log")
    ax[1].legend(fontsize=6.5)
    for a, h in zip(ax, "ab"):
        a.set_title(f"({h})", loc="left")
    fig.tight_layout()
    kaydet(fig, SEKIL, "sekil6_monte_carlo")


if __name__ == "__main__":
    main()
