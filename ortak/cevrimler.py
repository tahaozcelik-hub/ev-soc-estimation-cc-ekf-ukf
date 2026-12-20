"""Surus cevrimleri: NEDC (analitik tanim), FTP-75 (MATLAB Powertrain Blockset verisi),
sentetik egimli gidis-donus guzergahi ve GPX dosyasindan guzergah okuma.

Tum fonksiyonlar 1 s ornekleme ile su sozlugu dondurur:
    {'ad': str, 't': [s], 'v': [m/s], 'egim': [rad]}
"""
from pathlib import Path

import numpy as np

VERI = Path(__file__).resolve().parent / "veri"


def _kirik_cizgi(noktalar):
    """(zaman [s], hiz [km/h]) kirik noktalarindan 1 s ornekli hiz profili."""
    t_k, v_k = np.array(noktalar, dtype=float).T
    t = np.arange(0, t_k[-1] + 1)
    return t, np.interp(t, t_k, v_k) / 3.6


def nedc():
    """UN/ECE R83 NEDC: 4 x ECE-15 (195 s) + EUDC (400 s) = 1180 s, ~11.0 km."""
    # vites degisim araliklari (sabit hiz) dahil ayrintili kirilma noktalari
    ece = [(0, 0), (11, 0), (15, 15), (23, 15), (25, 10), (28, 0), (49, 0), (54, 15), (56, 15),
           (61, 32), (85, 32), (93, 10), (96, 0), (117, 0), (122, 15), (124, 15), (133, 35),
           (135, 35), (143, 50), (155, 50), (163, 35), (176, 35), (178, 32), (185, 10),
           (188, 0), (195, 0)]
    eudc = [(0, 0), (20, 0), (25, 15), (27, 15), (36, 35), (38, 35), (46, 50), (48, 50),
            (61, 70), (111, 70), (119, 50), (188, 50), (201, 70), (251, 70), (286, 100),
            (316, 100), (336, 120), (346, 120), (362, 80), (370, 50), (380, 0), (400, 0)]
    nok = []
    for k in range(4):
        nok += [(t + 195 * k, v) for t, v in ece][(1 if k else 0):]
    nok += [(t + 780, v) for t, v in eudc][1:]
    t, v = _kirik_cizgi(nok)
    return {"ad": "NEDC", "t": t, "v": v, "egim": np.zeros_like(t, dtype=float)}


def ftp75():
    """EPA FTP-75 (MATLAB R2024b autoblks/cycleFTP75.mat'tan disa aktarilmis, m/s).
    Orijinal veride 1370-1969 s arasi 10 dk'lik sicak bekleme (soak) bulunur; enerji
    hesabini bozmamak icin bu durma araligi cikarilmistir (1874 s surus)."""
    d = np.loadtxt(VERI / "FTP75.csv", delimiter=",")
    t, v = d[:, 0], d[:, 1]
    # bekleme araligini bul: 500 s'den uzun kesintisiz sifir hiz
    sifir = v < 1e-6
    bas, en_uzun = None, (0, 0)
    for i, s in enumerate(np.append(sifir, False)):
        if s and bas is None:
            bas = i
        elif not s and bas is not None:
            if i - bas > en_uzun[1] - en_uzun[0]:
                en_uzun = (bas, i)
            bas = None
    if en_uzun[1] - en_uzun[0] > 500:
        v = np.concatenate([v[:en_uzun[0] + 1], v[en_uzun[1] - 1:]])
    t = np.arange(len(v), dtype=float)
    return {"ad": "FTP-75", "t": t, "v": v, "egim": np.zeros_like(t)}


def _profil_uret(bolumler, a_max=1.2, d_max=1.5, seed=0):
    """Bolum listesinden (hedef hiz km/h, mesafe m, durus sonu bekleme s) ivme sinirli hiz profili."""
    rng = np.random.default_rng(seed)
    v_list = [0.0]
    for v_hedef_kmh, mesafe, bekleme in bolumler:
        v_h = v_hedef_kmh / 3.6
        s = 0.0
        v = v_list[-1]
        # seyir hizindaki yavas dalgalanma: alcak gecirgen suzulmus gurultu (~%3)
        gurultu = np.convolve(rng.standard_normal(int(mesafe) + 200), np.hanning(90), "same")
        gurultu /= gurultu.std()
        frenleme, k = False, 0
        # hizlanma + seyir + yavaslama (frene baslaninca durana kadar surer)
        while s < mesafe:
            kalan = mesafe - s
            frenleme |= kalan <= v ** 2 / (2 * d_max) + v
            if frenleme:
                v = max(v - d_max, 0.0)
                if v == 0.0:
                    break
            else:
                k += 1
                hedef = v_h * (1 + 0.03 * gurultu[k % len(gurultu)])
                v = min(v + a_max, hedef) if v < hedef else max(v - 0.4, hedef)
            s += v
            v_list.append(v)
        while v > 0:
            v = max(v - d_max, 0.0)
            v_list.append(v)
        v_list += [0.0] * int(bekleme)
    return np.array(v_list)


def egimli_guzergah(seed=7):
    """Sentetik gidis-donus egimli guzergah (sehir ici + yokus + sehirlerarasi).

    Gidiste ~180 m tirmanis, donuste ayni yoldan inis yapilir; net yukseklik farki sifirdir.
    Gercek bir guzergah icin `gpx_guzergah()` kullanilmalidir.
    """
    gidis = [(40, 400, 20), (50, 600, 30), (30, 250, 15), (50, 800, 25), (40, 500, 20),
             (60, 1500, 10), (70, 2500, 0), (80, 3000, 15), (50, 700, 20), (30, 300, 30)]
    v_g = _profil_uret(gidis, seed=seed)
    s_g = np.cumsum(v_g)
    L = s_g[-1]
    # yukseklik profili (mesafenin fonksiyonu): sehir ici hafif inis-cikis, ortada uzun yokus
    def yukseklik(s):
        return (5 * np.sin(2 * np.pi * s / 900) + 170 / (1 + np.exp(-(s - 0.55 * L) / 700)))
    z_g = yukseklik(s_g)
    v_d = _profil_uret(gidis[::-1], seed=seed + 1)
    s_d = np.cumsum(v_d)
    z_d = yukseklik(np.clip(L - s_d * L / s_d[-1], 0, L))
    v = np.concatenate([v_g, v_d])
    z = np.concatenate([z_g, z_d])
    s = np.cumsum(v)
    dz = np.gradient(z)
    ds = np.maximum(np.gradient(s), 1e-3)
    egim = np.where(v > 0.1, np.arctan(np.clip(dz / ds, -0.12, 0.12)), 0.0)
    t = np.arange(len(v), dtype=float)
    return {"ad": "Egimli", "t": t, "v": v, "egim": egim, "z": z}


def gpx_guzergah(yol, ad="GPX"):
    """GPX dosyasindan (zaman damgali iz noktalari) hiz ve egim profili cikarir."""
    import xml.etree.ElementTree as ET
    from datetime import datetime
    ns = {"g": "http://www.topografix.com/GPX/1/1"}
    kok = ET.parse(yol).getroot()
    lat, lon, ele, zam = [], [], [], []
    for p in kok.iter("{http://www.topografix.com/GPX/1/1}trkpt"):
        lat.append(float(p.get("lat")))
        lon.append(float(p.get("lon")))
        ele.append(float(p.find("g:ele", ns).text))
        zam.append(datetime.fromisoformat(p.find("g:time", ns).text.replace("Z", "+00:00")).timestamp())
    lat, lon, ele, zam = map(np.array, (lat, lon, ele, zam))
    R = 6371e3
    dx = R * np.radians(np.diff(lon)) * np.cos(np.radians(lat[:-1]))
    dy = R * np.radians(np.diff(lat))
    s = np.concatenate([[0], np.cumsum(np.hypot(dx, dy))])
    t = np.arange(0, zam[-1] - zam[0] + 1)
    s_t = np.interp(t, zam - zam[0], s)
    z_t = np.interp(t, zam - zam[0], ele)
    v = np.clip(np.gradient(s_t), 0, None)
    v = np.convolve(v, np.ones(5) / 5, mode="same")
    egim = np.where(v > 0.5, np.arctan(np.clip(np.gradient(z_t) / np.maximum(v, 0.5), -0.15, 0.15)), 0.0)
    return {"ad": ad, "t": t, "v": v, "egim": egim, "z": z_t}


def tum_cevrimler():
    return [nedc(), ftp75(), egimli_guzergah()]


def ozet(c):
    v = c["v"]
    a = np.gradient(v)
    return {"sure_s": len(v) - 1, "mesafe_km": np.trapz(v) / 1e3, "v_ort_kmh": 3.6 * v.mean(),
            "v_max_kmh": 3.6 * v.max(), "a_max": a.max(), "d_max": a.min()}
