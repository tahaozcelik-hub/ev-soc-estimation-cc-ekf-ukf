"""Paper 2 figures in English for Engineering Perspective (journal quality).

Times New Roman 8 pt (STIX math), 600 dpi, single column 8.8 cm / full width 18.0 cm
(template: US Letter, 0.5 in margins, two columns of ~9.2 cm).
The pipeline figure (Fig. 1) is produced separately by ep_pipeline.py.

Run:  python ep_figures.py        (writes figures_ep/; scenario time series cached in figures_ep/cache.pkl)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
sys.path.insert(0, str(KOK.parent))
import analiz as an  # noqa: E402
import hucre_modeli as hm  # noqa: E402
import tanilama  # noqa: E402
from ortak.cizim import KATEGORIK, plt  # noqa: E402

OUT = KOK / "figures_ep"
OUT.mkdir(exist_ok=True)
CACHE = OUT / "cache.pkl"
CM = 1 / 2.54
ONE, TWO = 8.8 * CM, 18.0 * CM
INK, INK2, GRID = "#1d2433", "#4a5263", "#e4e7ec"
M = an.YONTEMLER
COL = an.RENK
MARK = dict(zip(M, "osD^"))
LS = {"CC": (0, (4, 1.5)), "EKF-1RC": "-", "EKF-2RC": "-", "UKF-2RC": (0, (1.2, 1.0))}

plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8,
    "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "lines.linewidth": 1.0, "axes.linewidth": 0.6,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.45,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.direction": "in", "ytick.direction": "in",
    "axes.spines.top": True, "axes.spines.right": True, "legend.frameon": True,
    "legend.framealpha": 0.92, "legend.edgecolor": "#c9ced6", "legend.fancybox": False,
    "axes.formatter.use_locale": False, "savefig.dpi": 600, "savefig.pad_inches": 0.02,
    "figure.dpi": 110,
})
SCEN_EN = {"S1 Nominal": "S1 Nominal", "S2 Baslangic hatasi": "S2 Initial SOC error",
           "S3 Akim ofseti": "S3 Current offset", "S4 Dusuk sicaklik": "S4 5 °C, 25 °C parameters",
           "S4K Sicaklik kompanzasyonlu": "S4K 5 °C, 5 °C parameters", "S5 Birlesik": "S5 Combined"}
SEG_EN = {"FTP-75": ("FTP-75", KATEGORIK[1]), "Egimli": ("Hilly route", KATEGORIK[2]),
          "NEDC": ("NEDC", KATEGORIK[0]), "Bekleme": ("Rest", "#d5d9e0")}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def panel(a, letter, title=""):
    a.set_title(f"({letter}) {title}".strip(), loc="left", pad=3)


# ------------------------------------------------------------------ data (re-run of analiz.py, same seeds)
def compute():
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    MOD, TAN, HPPC = {}, {}, {}
    for T_C in (25, 5):
        MOD[T_C], TAN[T_C], HPPC[T_C], _ = an.parametre_tanila(float(T_C))
    I, ad = an.surus_akim_profili()
    rec = {}
    for sn, p in an.SENARYOLAR.items():
        soc_g, V_g, n = an.HUCRE.simule(I, T_C=p["T_C"], soc0=an.SOC0)
        I_o, V_o = hm.olcum(I[:n], V_g, ofset_I=p["ofset"], seed=11)
        S, _ = an.kestir_hepsi(I_o, V_o, p["soc0_tahmin"], MOD[p["param"]])
        rec[sn] = {"soc": soc_g, "V": V_g, "I": I[:n], "S": S}
        print("  ", sn, "done")
    d = {"MOD": {T: {n: vars(m) for n, m in MOD[T].items()} for T in MOD}, "TAN": TAN, "HPPC": HPPC,
         "ad": ad, "rec": rec}
    CACHE.write_bytes(pickle.dumps(d))
    return d


# ------------------------------------------------------------------ figures
def fig_profile(d):
    k, ad = d["rec"]["S1 Nominal"], d["ad"][: len(d["rec"]["S1 Nominal"]["I"])]
    t = np.arange(len(k["I"])) / 3600
    fig, ax = plt.subplots(3, 1, figsize=(TWO, 8.4 * CM), sharex=True,
                           gridspec_kw={"height_ratios": [1.15, 1, 1]})
    # driving-segment strip on top of panel (a)
    edges = np.flatnonzero(ad[1:] != ad[:-1]) + 1
    starts, ends = np.r_[0, edges], np.r_[edges, len(ad)]
    for s0, s1 in zip(starts, ends):
        lab, c = SEG_EN[ad[s0]]
        ax[0].axvspan(s0 / 3600, s1 / 3600, ymin=0.93, ymax=1.0, color=c, lw=0, alpha=0.9)
    ax[0].plot(t, k["I"], lw=0.25, color=INK)
    ax[0].set_ylabel("Cell current (A)")
    ax[0].set_ylim(-5.2, 6.4)
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(color=SEG_EN[s][1], label=SEG_EN[s][0]) for s in ("FTP-75", "Egimli", "NEDC", "Bekleme")],
                 ncol=4, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=6.8, handlelength=1.2,
                 columnspacing=1.0, frameon=False, borderaxespad=0.1)
    ax[1].plot(t, k["V"], lw=0.3, color=KATEGORIK[0])
    ax[1].set_ylabel("Terminal voltage (V)")
    ax[2].plot(t, 100 * k["soc"], color=KATEGORIK[0], lw=1.1)
    ax[2].set(ylabel="SOC (%)", xlabel="Time (h)", xlim=(0, t[-1]), ylim=(0, 100))
    for a, h in zip(ax, "abc"):
        panel(a, h)
    fig.align_ylabels(ax)
    fig.tight_layout(h_pad=0.25)
    save(fig, "fig2_current_voltage_soc_profile")


def fig_hppc(d):
    I, V, soc = d["HPPC"][25]
    tan = d["TAN"][25]
    b = 1800 + 3180 * 4                                      # pulse block starting at 59 % SOC (row 4)
    sl = slice(b - 20, b + 700)
    t = np.arange(sl.stop - sl.start)
    fig, ax = plt.subplots(2, 1, figsize=(ONE, 9.6 * CM))
    ax[0].plot(t, V[sl], color=INK, lw=1.8, label="Reference cell")
    for n, c, ls in ((1, KATEGORIK[1], "--"), (2, KATEGORIK[0], (0, (1.5, 1.2)))):
        r = tan[n].iloc[4]
        th = [r.R0] + sum(([r[f"R{j + 1}"], r[f"tau{j + 1}"]] for j in range(n)), [])
        v = tanilama._model_gerilim(th, I[b - 20:b + 3180], soc[b - 20:b + 3180], n)[: len(t)]
        ax[0].plot(t, v, color=c, lw=1.1, ls=ls, label=f"{n}RC model (RMSE {r.rmse_mV:.1f} mV)")
    ax[0].set(xlabel="Time (s)", ylabel="Voltage (V)", xlim=(0, t[-1]))
    ax[0].legend(loc="lower right")
    for n, (c, mk) in ((1, (KATEGORIK[1], "s")), (2, (KATEGORIK[0], "o"))):
        ax[1].plot(100 * tan[n].soc, 1e3 * tan[n].R0, marker=mk, ms=3.6, color=c, lw=0.9,
                   mfc="white", mew=0.9, label=fr"Identified $R_0$ ({n}RC)")
    s = np.linspace(0.1, 1, 60)
    ax[1].plot(100 * s, 1e3 * an.HUCRE.R0 * an.HUCRE.soc_carpani(s), color=INK, lw=1.0, ls=":",
               label=r"True $R_0$ (reference cell)")
    ax[1].set(xlabel="SOC (%)", ylabel=r"$R_0$ (m$\Omega$)", ylim=(21.5, 40))
    ax[1].legend(loc="upper right")
    panel(ax[0], "a", "HPPC pulse block at 59 % SOC, 25 °C")
    panel(ax[1], "b", "Ohmic resistance vs. SOC")
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig3_hppc_identification")


def fig_initial_error(d, zoom=150):
    k = d["rec"]["S2 Baslangic hatasi"]
    t = np.arange(len(k["soc"]))
    fig, ax = plt.subplots(2, 1, figsize=(ONE, 9.6 * CM))
    ax[0].plot(t / 3600, 100 * k["soc"], color=INK, lw=2.2, label="True")
    for y in M:
        ax[0].plot(t / 3600, 100 * k["S"][y], color=COL[y], lw=1.0, ls=LS[y], label=y)
    ax[0].set(xlabel="Time (h)", ylabel="SOC (%)", xlim=(0, t[-1] / 3600), ylim=(-15, 100))
    ax[0].legend(ncol=2, loc="lower left", fontsize=6.8)
    z = slice(0, zoom)
    ax[1].axhspan(-2, 2, color="#eef0f3", lw=0, zorder=0)
    ax[1].text(zoom - 3, 2.6, "±2 % band", ha="right", fontsize=6.8, color=INK2)
    for y in M:
        ax[1].plot(t[z], 100 * (k["S"][y][z] - k["soc"][z]), color=COL[y], lw=1.1, ls=LS[y], label=y)
    ax[1].set(xlabel="Time (s)", ylabel="SOC error (%)", xlim=(0, zoom - 1), ylim=(-22, 6))
    panel(ax[0], "a", "S2: estimator initialised at 75 % (true 95 %)")
    panel(ax[1], "b", f"Error during the first {zoom} s")
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig4_initial_soc_error")


def fig_error_scenarios(d):
    ttl = {"S3 Akim ofseti": "S3 +50 mA current offset", "S4 Dusuk sicaklik": "S4 5 °C, 25 °C parameters",
           "S4K Sicaklik kompanzasyonlu": "S4K 5 °C, 5 °C parameters", "S5 Birlesik": "S5 Combined"}
    fig, ax = plt.subplots(1, 4, figsize=(TWO, 5.4 * CM))
    ylim = {"S3 Akim ofseti": (-22, 6), "S4 Dusuk sicaklik": None,
            "S4K Sicaklik kompanzasyonlu": (-6, 4), "S5 Birlesik": None}
    for a, s, h in zip(ax, ttl, "abcd"):
        k = d["rec"][s]
        t = np.arange(len(k["soc"])) / 3600
        a.axhspan(-2, 2, color="#eef0f3", lw=0, zorder=0)
        for y in M:
            a.plot(t, 100 * (k["S"][y] - k["soc"]), color=COL[y], lw=0.9, ls=LS[y], label=y)
        panel(a, h, ttl[s])
        a.set(xlabel="Time (h)", xlim=(0, t[-1]))
        if ylim[s]:
            a.set_ylim(*ylim[s])
    ax[0].set(ylabel="SOC error (%)")
    h_, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h_, l_, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.005), fontsize=7.2, handlelength=2.2)
    fig.tight_layout(w_pad=0.5, rect=(0, 0.07, 1, 1))
    save(fig, "fig5_error_scenarios")


def fig_rmse(df):
    sn = list(an.SENARYOLAR)
    fig, ax = plt.subplots(figsize=(TWO, 5.6 * CM))
    w = 0.19
    for j, y in enumerate(M):
        r = df[df.yontem == y].set_index("senaryo").loc[sn]
        x = np.arange(len(sn)) + (j - 1.5) * w
        ax.bar(x, r.RMSE, width=w - 0.02, color=COL[y], label=y, edgecolor="white", lw=0.4, zorder=3)
        for xi, v in zip(x, r.RMSE):
            ax.text(xi, v * 1.1, f"{v:.2f}" if v < 10 else f"{v:.1f}", ha="center", va="bottom",
                    fontsize=6, color=INK2, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.9))
    lab = ["S1\nNominal", "S2\nInitial SOC error", "S3\nCurrent offset", "S4\n5 °C, 25 °C param.",
           "S4K\n5 °C, 5 °C param.", "S5\nCombined"]
    ax.set_xticks(range(len(sn)), lab)
    ax.set(ylabel="RMSE (%)", yscale="log", ylim=(0.05, 300), xlim=(-0.55, len(sn) - 0.45))
    ax.axhline(1.0, color=INK2, lw=0.6, ls="--", zorder=2)
    ax.text(-0.5, 1.08, "1 %", fontsize=6.5, color=INK2, va="bottom")
    ax.legend(ncol=4, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    save(fig, "fig6_rmse_scenarios")


def fig_mc(df_mc):
    fig, ax = plt.subplots(2, 1, figsize=(ONE, 10.0 * CM))
    data = [df_mc[df_mc.yontem == y].RMSE.values for y in M]
    bp = ax[0].boxplot(data, tick_labels=M, patch_artist=True, widths=0.5, zorder=3,
                       medianprops=dict(color=INK, lw=1.0), whiskerprops=dict(lw=0.7, color=INK2),
                       capprops=dict(lw=0.7, color=INK2), boxprops=dict(lw=0.7, color=INK2),
                       flierprops=dict(marker="o", ms=2.5, mfc="white", mec=INK2, mew=0.6))
    for p, y in zip(bp["boxes"], M):
        p.set_facecolor(COL[y])
        p.set_alpha(0.85)
    rng = np.random.default_rng(0)
    for j, v in enumerate(data):
        ax[0].scatter(j + 1 + rng.uniform(-0.12, 0.12, len(v)), v, s=4, color=INK, lw=0, alpha=0.45, zorder=4)
    ax[0].set(yscale="log", ylabel="RMSE (%)")
    ax[0].grid(axis="x", visible=False)
    for y in M:
        r = df_mc[df_mc.yontem == y]
        ax[1].scatter(r.soc0_hata, r.RMSE, s=13, marker=MARK[y], color=COL[y], edgecolor="white", lw=0.3,
                      label=y, zorder=3)
    ax[1].set(xlabel="Initial SOC error (%)", ylabel="RMSE (%)", yscale="log")
    ax[1].legend(ncol=2, loc="upper center", fontsize=6.8)
    ax[1].set_ylim(top=ax[1].get_ylim()[1] * 6)
    panel(ax[0], "a", "RMSE distribution over 30 runs")
    panel(ax[1], "b", "RMSE vs. initial SOC error")
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig7_monte_carlo")


def main():
    d = compute()
    df = pd.read_csv(KOK / "sonuclar" / "tablo_senaryo_sonuclari.csv")
    # consistency check: cached series must reproduce the tabulated RMSE values
    for sn, k in d["rec"].items():
        for y in M:
            r = an.olcutler(k["soc"], k["S"][y])["RMSE"]
            ref = df[(df.senaryo == sn) & (df.yontem == y)].RMSE.item()
            assert abs(r - ref) < 2e-3, (sn, y, r, ref)
    fig_profile(d)
    fig_hppc(d)
    fig_initial_error(d)
    fig_error_scenarios(d)
    fig_rmse(df)
    fig_mc(pd.read_csv(KOK / "sonuclar" / "tablo_monte_carlo.csv"))
    print("written:", sorted(p.name for p in OUT.glob("fig*.png")))


if __name__ == "__main__":
    main()
