"""Makale sekilleri icin ortak matplotlib ayarlari ve renkler."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# kategorik sira sabit (dogrulanmis palet): 1 mavi, 2 turuncu, 3 su yesili, 4 sari, 5 magenta
KATEGORIK = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MOTOR_RENK = {"IPMSM": KATEGORIK[0], "SPMSM": KATEGORIK[1], "ASM": KATEGORIK[2]}
MOTOR_ISARET = {"IPMSM": "o", "SPMSM": "s", "ASM": "^"}
METIN = "#0b0b0b"
IKINCIL = "#52514e"
SIRALI = LinearSegmentedColormap.from_list("sirali", ["#eaf2fc", "#9cc3ef", "#2a78d6", "#103d73"])
IKI_YONLU = LinearSegmentedColormap.from_list("iki_yonlu", ["#b3471c", "#eb6834", "#e9e8e4", "#2a78d6", "#103d73"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.edgecolor": IKINCIL, "axes.labelcolor": METIN, "xtick.color": IKINCIL, "ytick.color": IKINCIL,
    "axes.grid": True, "grid.color": "#e3e2de", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight", "legend.frameon": False,
})


def kaydet(fig, klasor, ad):
    """PNG'yi once bellege uretir; hedef dosya baska bir surecce kilitliyse birkac kez dener."""
    import io
    import time
    klasor = Path(klasor)
    klasor.mkdir(parents=True, exist_ok=True)
    tampon = io.BytesIO()
    fig.savefig(tampon, format="png")
    plt.close(fig)
    for deneme in range(10):
        try:
            (klasor / f"{ad}.png").write_bytes(tampon.getvalue())
            return
        except OSError:
            time.sleep(1.0)
    yedek = klasor / f"{ad}_yeni.png"
    yedek.write_bytes(tampon.getvalue())
    print(f"UYARI: {ad}.png kilitli, {yedek.name} olarak kaydedildi")


def etiket(ad):
    """Veri anahtarlarini (ASCII) sekillerde Turkce karakterli gosterir."""
    return {"Egimli": "Eğimli"}.get(ad, ad)
