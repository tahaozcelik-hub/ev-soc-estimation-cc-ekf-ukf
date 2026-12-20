"""Deneysel dogrulama: CALCE INR 18650-20R (NMC, 2.0 Ah) acik veri seti.

* OCV-SOC: artimsal (incremental) OCV testi (SP20-3), 0 ve 25 C; sarj/desarj dallarinin ortalamasi
* Parametre tanilama: DST testi (SP20-2, %80 baslangic), 1RC/2RC dogrusal olmayan en kucuk kareler
* Degerlendirme: FUDS ve US06 testleri (SP20-2, %80 baslangic), 0 ve 25 C
* Referans SOC: cevrimcinin (Arbin) akim olcumuyle Coulomb sayma; kapasite = tam sarjdan
  2.5 V kesimine kadar bosaltilan net yuk (her test icin)

Calistirma: python calce_analiz.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

import calce_oku as co
import kestiriciler as ks

KOK = Path(__file__).resolve().parent
SONUC = KOK / "sonuclar"
YONTEMLER = ["CC", "EKF-1RC", "EKF-2RC", "UKF-2RC"]
GECIS = 300


# ------------------------------------------------------------------ OCV
def ocv_cikar(ad):
    """Artimsal OCV testinden dinlenme sonu gerilimleri -> (soc, V_desarj, V_sarj)."""
    d = co.oku(ad)
    seg = (d.adim != d.adim.shift()).cumsum()
    net = d.Qd - d.Qc                     # net bosaltilan yuk (kumulatif)
    noktalar = []                         # (net_yuk, V_son, dal)
    onceki_I = 0.0
    for _, s in d.groupby(seg):
        if len(s) < 2:
            continue
        sure = s.t.iloc[-1] - s.t.iloc[0]
        if np.abs(s.I).max() < 1e-3 and sure > 3000:
            dal = "d" if onceki_I < 0 else ("c" if onceki_I > 0 else "?")
            noktalar.append((net.loc[s.index[-1]], s.V.iloc[-1], dal))
        elif np.abs(s.I).max() >= 1e-3:
            onceki_I = s.I.iloc[-1] if abs(s.I.iloc[-1]) > 1e-3 else s.I[np.abs(s.I) > 1e-3].iloc[-1]
    p = pd.DataFrame(noktalar, columns=["net", "V", "dal"])
    # tam dolu: desarj darbelerinden onceki ilk dinlenme (sarj sonrasi) ; bos: 2.5 V sonrasi dinlenme
    tam = p.iloc[0]
    Q = p.net.max() - tam.net
    p["soc"] = 1.0 - (p.net - tam.net) / Q
    p.loc[0, "dal"] = "d"
    des = p[p.dal == "d"].sort_values("soc")
    # sarj dali: bos noktadan (2.5 V sonrasi dinlenme) tam sarja (CV sonrasi dinlenme) kendi yuk akisiyla olceklenir
    bos = p.net.max()
    sar = p[p.dal == "c"].copy()
    sar["soc"] = (bos - sar.net) / (bos - sar.net.min())
    sar = pd.concat([des[des.soc < 0.02], sar]).sort_values("soc")
    izgara = np.round(np.arange(0, 1.0001, 0.1), 2)
    Vd = np.interp(izgara, des.soc, des.V)
    Vc = np.interp(izgara, sar.soc, sar.V)
    return izgara, Vd, Vc, Q


def ocv_fonksiyonu(soc, Vd, Vc):
    v = 0.5 * (Vd + Vc)
    f = PchipInterpolator(soc, v)
    df = f.derivative()
    return (lambda z: f(np.clip(z, 0, 1))), (lambda z: df(np.clip(z, 0, 1)))


# ------------------------------------------------------------------ dinamik testler
def dinamik(ad):
    """Surus profili (adim 7) -> 1 s esit aralikli I (desarj +), V, referans SOC, kapasite."""
    d = co.oku(ad)
    net = d.Qd - d.Qc
    cv = d[d.adim == 3]
    tam_net = net.loc[cv.index[-1]] if len(cv) else net.iloc[0]
    s = d[d.adim == 7]
    Q = net.loc[s.index[-1]] - tam_net
    t = s.t.values - s.t.values[0]
    tg = np.arange(0, np.floor(t[-1]) + 1, 1.0)
    I = -np.interp(tg, t, s.I.values)
    V = np.interp(tg, t, s.V.values)
    soc = 1.0 - (np.interp(tg, t, net.loc[s.index].values) - tam_net) / Q
    return {"I": I, "V": V, "soc": soc, "Q": Q}


# ------------------------------------------------------------------ tanilama
def model_gerilim(th, I, soc, n_rc, ocv_f):
    R0, R, tau = th[0], np.array(th[1::2][:n_rc]), np.array(th[2::2][:n_rc])
    a = np.exp(-1.0 / tau)
    v = np.zeros(n_rc)
    out = np.empty(len(I))
    oc = ocv_f(soc)
    for k, i in enumerate(I):
        out[k] = oc[k] - v.sum() - R0 * i
        v = a * v + R * (1 - a) * i
    return out


def tanila(veri, ocv_f, n_rc, soc_min=0.10):
    m = veri["soc"] >= soc_min
    I, V, soc = veri["I"][m], veri["V"][m], veri["soc"][m]
    if n_rc == 1:
        x0, lo, hi = [0.05, 0.02, 30.0], [1e-4, 1e-4, 1.0], [0.5, 0.5, 3000.0]
    else:
        x0, lo, hi = [0.05, 0.02, 10.0, 0.02, 200.0], [1e-4, 1e-4, 1.0, 1e-4, 60.0], [0.5, 0.5, 60.0, 0.5, 3000.0]
    r = least_squares(lambda th: model_gerilim(th, I, soc, n_rc, ocv_f) - V, x0, bounds=(lo, hi), x_scale="jac")
    p = {"R0": r.x[0], "rmse_mV": 1e3 * np.sqrt(np.mean(r.fun ** 2))}
    for j in range(n_rc):
        p[f"R{j + 1}"], p[f"tau{j + 1}"] = r.x[1 + 2 * j], r.x[2 + 2 * j]
    return p


def modeller(par, Q, ocv_f, docv_f):
    p1, p2 = par[1], par[2]
    return {1: ks.ECM(p1["R0"], [p1["R1"]], [p1["tau1"]], Q_Ah=Q, ocv_f=ocv_f, docv_f=docv_f),
            2: ks.ECM(p2["R0"], [p2["R1"], p2["R2"]], [p2["tau1"], p2["tau2"]], Q_Ah=Q,
                      ocv_f=ocv_f, docv_f=docv_f)}


def olcutler(soc_g, soc_k, gecis=GECIS):
    e = 100 * (soc_k - soc_g)
    son = e[gecis:]
    icerde = np.where(np.abs(e) <= 2.0)[0]
    return {"RMSE": float(np.sqrt(np.mean(son ** 2))), "MAE": float(np.mean(np.abs(son))),
            "MaksHata": float(np.max(np.abs(son))),
            "Yakinsama_s": float(icerde[0]) if len(icerde) else np.nan}


def kestir(veri, soc0, mod, ofset=0.0):
    I = veri["I"] + ofset
    V = veri["V"]
    S = {"CC": ks.coulomb_sayma(I, soc0, Q_Ah=mod[1].Q / 3600)}
    S["EKF-1RC"], _ = ks.ekf(I, V, mod[1], soc0)
    S["EKF-2RC"], _ = ks.ekf(I, V, mod[2], soc0)
    S["UKF-2RC"], _ = ks.ukf(I, V, mod[2], soc0)
    return S


def main():
    # 1) OCV
    OCV, OCVTAB = {}, {}
    for T in (25, 0):
        soc, Vd, Vc, Qo = ocv_cikar(f"ocv_{T}C")
        OCV[T] = ocv_fonksiyonu(soc, Vd, Vc)
        OCVTAB[T] = pd.DataFrame({"soc": soc, "V_desarj": Vd, "V_sarj": Vc, "V_ort": 0.5 * (Vd + Vc)})
        print(f"OCV {T} C: Q_ocv-testi={Qo:.3f} Ah, maks. yari-histerezis={1e3 * np.max(np.abs(Vd - Vc)) / 2:.1f} mV")
        OCVTAB[T].round(4).to_csv(SONUC / f"calce_ocv_{T}C.csv", index=False)

    # 2) tanilama (DST)
    PAR, MOD = {}, {}
    for T in (25, 0):
        dst = dinamik(f"DST_{T}C_80")
        PAR[T] = {n: tanila(dst, OCV[T][0], n) for n in (1, 2)}
        PAR[T]["Q"] = dst["Q"]
        MOD[T] = modeller(PAR[T], dst["Q"], *OCV[T])
        print(f"{T} C  Q_DST={dst['Q']:.3f} Ah  1RC={json.dumps(PAR[T][1], default=float)}")
        print(f"      2RC={json.dumps(PAR[T][2], default=float)}")
    (SONUC / "calce_parametreler.json").write_text(json.dumps({str(k): v for k, v in PAR.items()}, indent=2,
                                                              default=float), encoding="utf-8")

    # 3) degerlendirme
    satir, kayit = [], {}
    for T in (25, 0):
        for cev in ("FUDS", "US06"):
            v = dinamik(f"{cev}_{T}C_80")
            # model gerilim dogrulamasi (gercek SOC ile, tanilama verisi disi)
            for n in (1, 2):
                p = PAR[T][n]
                th = [p["R0"]] + sum(([p[f"R{j + 1}"], p[f"tau{j + 1}"]] for j in range(n)), [])
                vm = model_gerilim(th, v["I"], v["soc"], n, OCV[T][0])
                m = v["soc"] >= 0.10
                satir.append({"test": f"{cev} {T} C", "senaryo": "V-dogrulama", "yontem": f"{n}RC",
                              "RMSE": 1e3 * float(np.sqrt(np.mean((vm - v["V"])[m] ** 2)))})
            senaryolar = {"E1 Nominal": (v["soc"][0], MOD[T], 0.0),
                          "E2 Baslangic -20": (v["soc"][0] - 0.20, MOD[T], 0.0),
                          "E3 Ofset +20 mA": (v["soc"][0], MOD[T], 0.02)}
            if T == 0:
                senaryolar["E4 0 C, 25 C par."] = (v["soc"][0], MOD[25], 0.0)
            for sn, (s0, mod, of) in senaryolar.items():
                S = kestir(v, s0, mod, of)
                kayit[(cev, T, sn)] = {"soc": v["soc"], "S": S, "I": v["I"], "V": v["V"]}
                for y in YONTEMLER:
                    satir.append({"test": f"{cev} {T} C", "senaryo": sn, "yontem": y, **olcutler(v["soc"], S[y])})
            print(f"{cev} {T} C: {len(v['I'])} s, Q={v['Q']:.3f} Ah, SOC {v['soc'][0]:.3f}->{v['soc'][-1]:.3f}, "
                  f"ort|I|={np.abs(v['I']).mean():.2f} A")
    df = pd.DataFrame(satir)
    df.round(4).to_csv(SONUC / "tablo_calce_sonuclari.csv", index=False)
    pd.to_pickle({"kayit": kayit, "ocv": OCVTAB, "par": PAR}, SONUC / "calce_kayit.pkl")
    pd.set_option("display.width", 220)
    print(df[df.senaryo == "V-dogrulama"].pivot_table(index="test", columns="yontem", values="RMSE").round(1))
    e = df[df.senaryo != "V-dogrulama"]
    print(e.pivot_table(index=["senaryo", "test"], columns="yontem", values="RMSE").round(2))
    print(e.pivot_table(index=["senaryo", "test"], columns="yontem", values="MAE").round(2))
    print(e.pivot_table(index=["senaryo", "test"], columns="yontem", values="Yakinsama_s").round(0))


if __name__ == "__main__":
    main()
