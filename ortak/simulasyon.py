"""Surus cevrimi boyunca motor + evirici + batarya enerji akisi (geriye donuk, 1 s adim)."""
import numpy as np

from . import arac as arac_mod
from . import batarya, motorlar, yariiletken


def surus(motor, cevrim, arac=arac_mod.Arac(), paket=batarya.Paket(), kontrol="sistem",
          eleman=yariiletken.SI_IGBT, yontem="SVPWM", fsw=10e3, soc0=0.9):
    b = arac_mod.boylamsal(cevrim, arac)
    w, T_ist = b["w_m"], b["T_m"]
    T_maks = motorlar.zarf(motor, w, +1)
    T_min = motorlar.zarf(motor, w, -1)
    # motor torku: cekiste zarfla sinirli (asilirsa karsilanamayan nokta), frende rejeneratif sinir
    rejen_izin = b["v"] >= arac.v_rejen_min
    T_m = np.where(T_ist >= 0, np.minimum(T_ist, T_maks),
                   np.where(rejen_izin, np.maximum(T_ist, T_min), 0.0))
    karsilanamayan = (T_ist > T_maks + 1e-6).sum()
    r = motor.coz(w, T_m, kontrol=kontrol)
    hareket = w > 1e-3
    for k in ("P_cu", "P_fe", "P_mek", "P_kayip", "P_el", "I", "m"):
        r[k] = np.where(hareket, r[k], 0.0)
    ev = yariiletken.evirici_kaybi(r["I"], np.minimum(r["m"], motorlar.V_MAKS / (motorlar.VDC / 2)),
                                   r["phi"], Vdc=motorlar.VDC, fsw=fsw, eleman=eleman, yontem=yontem)
    P_ev = np.where(r["I"] > 1e-6, ev["toplam"], 0.0)
    P_dc = r["P_el"] + P_ev + arac.P_yard
    bat = paket.surus(P_dc, soc0=soc0)
    # tekerlek-motor arasi: disli kaybi ve surtunmeli fren (motor mili esdegeri)
    P_mil = T_m * w
    P_disli = np.where(P_mil >= 0, P_mil * (1 - arac.eta_g), -P_mil * (1 / arac.eta_g - 1))
    P_fren = np.where(T_ist < 0, (T_m - T_ist) * w / arac.eta_g, 0.0)
    return {"cevrim": cevrim, "b": b, "T_m": T_m, "T_ist": T_ist, "w": w, "motor": r,
            "P_ev": P_ev, "P_ev_iletim": np.where(r["I"] > 1e-6, ev["iletim"], 0.0),
            "P_ev_anahtarlama": np.where(r["I"] > 1e-6, ev["anahtarlama"], 0.0),
            "P_dc": P_dc, "bat": bat, "P_fren": P_fren, "P_disli": P_disli,
            "karsilanamayan": int(karsilanamayan), "paket": paket, "arac": arac}


def enerji_ozeti(s):
    """Wh cinsinden enerji bilesenleri ve Wh/km tuketim."""
    Wh = lambda P: float(np.sum(P)) / 3600.0
    mesafe = float(np.sum(s["b"]["v"])) / 1e3
    r = s["motor"]
    P_mil = s["T_m"] * s["w"]
    o = {
        "mesafe_km": mesafe,
        "E_cekis_mil": Wh(np.clip(P_mil, 0, None)),
        "E_rejen_mil": -Wh(np.clip(P_mil, None, 0)),
        "E_rejen_dc": -Wh(np.clip(s["P_dc"] - s["arac"].P_yard, None, 0)),
        "E_fren": Wh(s["P_fren"]),
        "E_disli": Wh(s["P_disli"]),
        "E_bakir": Wh(r["P_cu"]),
        "E_demir": Wh(r["P_fe"]),
        "E_mekanik": Wh(r["P_mek"]),
        "E_evirici": Wh(s["P_ev"]),
        "E_yardimci": Wh(np.full_like(s["P_dc"], s["arac"].P_yard)),
        "E_batarya_kayip": Wh(s["bat"]["P_kayip"]),
        "E_dc_net": Wh(s["P_dc"]),
        "E_batarya_net": Wh(s["bat"]["P_ic"]),
    }
    o["E_motor_kayip"] = o["E_bakir"] + o["E_demir"] + o["E_mekanik"]
    o["Wh_km"] = o["E_batarya_net"] / mesafe
    o["menzil_km"] = 0.8 * s["paket"].E_kWh * 1e3 / o["Wh_km"]         # %90 -> %10 SOC
    # cevrim ortalama verimi: (cekis mil enerjisi + rejen elektrik enerjisi) / (cekis elektrik + rejen mil)
    cek, rej = P_mil > 0, P_mil < 0
    o["eta_motor_cevrim"] = float((P_mil[cek].sum() - r["P_el"][rej].sum()) /
                                  max(r["P_el"][cek].sum() - P_mil[rej].sum(), 1e-9))
    P_ac = r["P_el"] + s["P_ev"]
    o["eta_surucu_cevrim"] = float((P_mil[cek].sum() - P_ac[rej].sum()) /
                                   max(P_ac[cek].sum() - P_mil[rej].sum(), 1e-9))
    o["karsilanamayan_s"] = s["karsilanamayan"]
    return o
