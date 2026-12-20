"""Revised figures (R1) for Engineering Perspective.

Changes with respect to ep_figures.py: larger fonts (10 pt labels, 9 pt ticks/legends, matching the 10 pt
main text), consistent y-scales in the error-scenario figure, and new figures for the driving cycles, the S4
sensitivity analysis, the extended Monte Carlo analysis and the experimental validation (CALCE data).

Run:  python ep_figures_r1.py      (after analiz_r1.py and calce_analiz.py)  -> figures_r1/
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
sys.path.insert(0, str(KOK.parent))
import ep_figures as F  # noqa: E402  (data cache, styles)
from ep_figures import CM, ONE, TWO, INK, INK2, M, COL, LS, MARK, panel, plt  # noqa: E402
from ortak import cevrimler  # noqa: E402
from ortak.cizim import KATEGORIK  # noqa: E402

OUT = KOK / "figures_r1"
OUT.mkdir(exist_ok=True)
RES = KOK / "sonuclar"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "lines.linewidth": 1.1})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 2 driving cycles (new)
def fig_cycles():
    cyc = [("NEDC", cevrimler.nedc()), ("FTP-75", cevrimler.ftp75()), ("Hilly route", cevrimler.egimli_guzergah())]
    st = pd.read_csv(RES / "r1_cevrim_istatistik.csv")
    fig, ax = plt.subplots(1, 3, figsize=(TWO, 6.2 * CM), gridspec_kw={"width_ratios": [1180, 1877, 2400]})
    for a, (nm, c), h, col in zip(ax, cyc, "abc", (KATEGORIK[0], KATEGORIK[1], KATEGORIK[2])):
        t = c["t"]
        a.plot(t / 60, 3.6 * c["v"], color=col, lw=1.0)
        a.set(xlabel="Time (min)", xlim=(0, t[-1] / 60), ylim=(0, 135))
        r = st.iloc[[0, 1, 2][["NEDC", "FTP-75", "Egimli"].index(c["ad"])]]
        panel(a, h, nm)
    ax[0].set_ylabel("Speed (km/h)")
    # elevation and grade of the hilly route on a secondary axis
    c = cyc[2][1]
    b = ax[2].twinx()
    b.fill_between(c["t"] / 60, 0, c["z"] - c["z"].min(), color=INK2, alpha=0.13, lw=0)
    b.plot(c["t"] / 60, c["z"] - c["z"].min(), color=INK2, lw=0.9, ls="--", label="Elevation")
    b.set_ylabel("Relative elevation (m)", color=INK2)
    b.set_ylim(0, 540)
    b.grid(False)
    b.tick_params(axis="y", colors=INK2)
    ax[2].set_zorder(b.get_zorder() + 1)
    ax[2].patch.set_visible(False)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig2_driving_cycles")


# ------------------------------------------------------------------ Fig. 3 current/voltage/SOC (larger fonts)
def fig_profile(d):
    k, ad = d["rec"]["S1 Nominal"], d["ad"][: len(d["rec"]["S1 Nominal"]["I"])]
    t = np.arange(len(k["I"])) / 3600
    fig, ax = plt.subplots(3, 1, figsize=(TWO, 10.5 * CM), sharex=True, gridspec_kw={"height_ratios": [1.2, 1, 1]})
    edges = np.flatnonzero(ad[1:] != ad[:-1]) + 1
    for s0, s1 in zip(np.r_[0, edges], np.r_[edges, len(ad)]):
        lab, c = F.SEG_EN[ad[s0]]
        ax[0].axvspan(s0 / 3600, s1 / 3600, ymin=0.92, ymax=1.0, color=c, lw=0, alpha=0.9)
    ax[0].plot(t, k["I"], lw=0.25, color=INK)
    ax[0].set(ylabel="Cell current (A)", ylim=(-5.2, 6.6))
    from matplotlib.patches import Patch
    ax[0].legend(handles=[Patch(color=F.SEG_EN[s][1], label=F.SEG_EN[s][0]) for s in ("FTP-75", "Egimli", "NEDC",
                                                                                     "Bekleme")],
                 ncol=4, loc="lower right", bbox_to_anchor=(1.0, 1.0), handlelength=1.2, columnspacing=1.0,
                 frameon=False, borderaxespad=0.1)
    ax[1].plot(t, k["V"], lw=0.3, color=KATEGORIK[0])
    ax[1].set_ylabel("Terminal voltage (V)")
    ax[2].plot(t, 100 * k["soc"], color=KATEGORIK[0], lw=1.2)
    ax[2].set(ylabel="SOC (%)", xlabel="Time (h)", xlim=(0, t[-1]), ylim=(0, 100))
    for a, h in zip(ax, "abc"):
        panel(a, h)
    fig.align_ylabels(ax)
    fig.tight_layout(h_pad=0.3)
    save(fig, "fig3_current_voltage_soc_profile")


def fig_hppc(d):
    I, V, soc = d["HPPC"][25]
    tan = d["TAN"][25]
    b = 1800 + 3180 * 4
    sl = slice(b - 20, b + 700)
    t = np.arange(sl.stop - sl.start)
    fig, ax = plt.subplots(2, 1, figsize=(ONE, 11.0 * CM))
    ax[0].plot(t, V[sl], color=INK, lw=1.8, label="Reference cell")
    import tanilama
    for n, c, ls in ((1, KATEGORIK[1], "--"), (2, KATEGORIK[0], (0, (1.5, 1.2)))):
        r = tan[n].iloc[4]
        th = [r.R0] + sum(([r[f"R{j + 1}"], r[f"tau{j + 1}"]] for j in range(n)), [])
        v = tanilama._model_gerilim(th, I[b - 20:b + 3180], soc[b - 20:b + 3180], n)[: len(t)]
        ax[0].plot(t, v, color=c, lw=1.1, ls=ls, label=f"{n}RC model ({r.rmse_mV:.1f} mV)")
    ax[0].set(xlabel="Time (s)", ylabel="Voltage (V)", xlim=(0, t[-1]))
    ax[0].legend(loc="lower right", fontsize=8.5)
    for n, (c, mk) in ((1, (KATEGORIK[1], "s")), (2, (KATEGORIK[0], "o"))):
        ax[1].plot(100 * tan[n].soc, 1e3 * tan[n].R0, marker=mk, ms=4, color=c, lw=0.9, mfc="white", mew=0.9,
                   label=fr"Identified $R_0$ ({n}RC)")
    s = np.linspace(0.1, 1, 60)
    ax[1].plot(100 * s, 1e3 * F.an.HUCRE.R0 * F.an.HUCRE.soc_carpani(s), color=INK, lw=1.0, ls=":",
               label=r"True $R_0$")
    ax[1].set(xlabel="SOC (%)", ylabel=r"$R_0$ (m$\Omega$)", ylim=(21.5, 41))
    ax[1].legend(loc="upper right", fontsize=8.5)
    panel(ax[0], "a", "Pulse block at 59 % SOC, 25 °C")
    panel(ax[1], "b", "Ohmic resistance vs. SOC")
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig4_hppc_identification")


def fig_initial_error(d, zoom=150):
    k = d["rec"]["S2 Baslangic hatasi"]
    t = np.arange(len(k["soc"]))
    fig, ax = plt.subplots(2, 1, figsize=(ONE, 11.0 * CM))
    ax[0].plot(t / 3600, 100 * k["soc"], color=INK, lw=2.2, label="True")
    for y in M:
        ax[0].plot(t / 3600, 100 * k["S"][y], color=COL[y], lw=1.0, ls=LS[y], label=y)
    ax[0].set(xlabel="Time (h)", ylabel="SOC (%)", xlim=(0, t[-1] / 3600), ylim=(-20, 100))
    ax[0].legend(ncol=2, loc="lower left", fontsize=8.5)
    z = slice(0, zoom)
    ax[1].axhspan(-2, 2, color="#eef0f3", lw=0, zorder=0)
    ax[1].text(zoom - 3, 2.6, "±2 % band", ha="right", fontsize=8.5, color=INK2)
    for y in M:
        ax[1].plot(t[z], 100 * (k["S"][y][z] - k["soc"][z]), color=COL[y], lw=1.1, ls=LS[y])
    ax[1].set(xlabel="Time (s)", ylabel="SOC error (%)", xlim=(0, zoom - 1), ylim=(-22, 7))
    panel(ax[0], "a", "S2: initial estimate 75 % (true 95 %)")
    panel(ax[1], "b", f"Error during the first {zoom} s")
    fig.tight_layout(h_pad=0.6)
    save(fig, "fig5_initial_soc_error")


# ------------------------------------------------------------------ Fig. 6 error scenarios, common scales
def fig_error_scenarios(d):
    ttl = {"S3 Akim ofseti": "S3 +50 mA offset", "S4 Dusuk sicaklik": "S4 5 °C, 25 °C par.",
           "S4K Sicaklik kompanzasyonlu": "S4K 5 °C, 5 °C par.", "S5 Birlesik": "S5 Combined"}
    fig, ax = plt.subplots(2, 4, figsize=(TWO, 10.0 * CM), sharex="col", sharey="row")
    for j, (s, h) in enumerate(zip(ttl, "abcd")):
        k = d["rec"][s]
        t = np.arange(len(k["soc"])) / 3600
        for row in (0, 1):
            a = ax[row, j]
            a.axhspan(-2, 2, color="#eef0f3", lw=0, zorder=0)
            for y in M:
                if row == 1 and y == "CC":
                    continue
                a.plot(t, 100 * (k["S"][y] - k["soc"]), color=COL[y], lw=0.8, ls=LS[y], label=y)
            a.set_xlim(0, t[-1])
        panel(ax[0, j], h, ttl[s])
        panel(ax[1, j], "efgh"[j], "Kalman filters (zoom)")
        ax[1, j].set_xlabel("Time (h)")
    ax[0, 0].set(ylim=(-45, 70), ylabel="SOC error (%)")
    ax[1, 0].set(ylim=(-6, 6), ylabel="SOC error (%)")
    h_, l_ = ax[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.01), handlelength=2.2)
    fig.tight_layout(w_pad=0.4, h_pad=0.5, rect=(0, 0.06, 1, 1))
    save(fig, "fig6_error_scenarios")


def fig_rmse(df):
    sn = list(F.an.SENARYOLAR)
    fig, ax = plt.subplots(figsize=(TWO, 6.4 * CM))
    w = 0.19
    for j, y in enumerate(M):
        r = df[df.yontem == y].set_index("senaryo").loc[sn]
        x = np.arange(len(sn)) + (j - 1.5) * w
        ax.bar(x, r.RMSE, width=w - 0.02, color=COL[y], label=y, edgecolor="white", lw=0.4, zorder=3)
        for xi, v in zip(x, r.RMSE):
            ax.text(xi, v * 1.1, f"{v:.2f}" if v < 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=7,
                    color=INK2, zorder=4, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.9))
    lab = ["S1\nNominal", "S2\nInitial error", "S3\nCurrent offset", "S4\n5 °C, 25 °C par.",
           "S4K\n5 °C, 5 °C par.", "S5\nCombined"]
    ax.set_xticks(range(len(sn)), lab)
    ax.set(ylabel="RMSE (%)", yscale="log", ylim=(0.05, 400), xlim=(-0.55, len(sn) - 0.45))
    ax.axhline(1.0, color=INK2, lw=0.6, ls="--", zorder=2)
    ax.text(-0.5, 1.08, "1 %", fontsize=8, color=INK2, va="bottom")
    ax.legend(ncol=4, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    save(fig, "fig7_rmse_scenarios")


# ------------------------------------------------------------------ Fig. 8 S4 sensitivity (new)
def fig_sensitivity(kay):
    df = pd.read_csv(RES / "r1_duyarlilik.csv")
    q = df[df.param == "q_v"]
    fig, ax = plt.subplots(1, 2, figsize=(TWO, 6.6 * CM), gridspec_kw={"width_ratios": [1, 1.25]})
    sty = {"S1": ("-", "o"), "S4": ("--", "s"), "S4K": (":", "^")}
    for (sn, y), r in q.groupby(["senaryo", "yontem"]):
        r = r.sort_values("deger")
        ax[0].plot(r.deger, r.RMSE, color=COL[y], ls=sty[sn][0], marker=sty[sn][1], ms=4, mfc="white", mew=0.9,
                   lw=1.0)
    ax[0].axvline(1e-6, color=INK2, lw=0.6, ls="-.")
    ax[0].text(1.25e-6, 0.13, "nominal", fontsize=8, color=INK2, rotation=90, va="bottom")
    ax[0].set(xscale="log", yscale="log", xlabel=r"Process noise of the RC states $q_v$ (V$^2$)",
              ylabel="RMSE (%)", ylim=(0.1, 100))
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=COL[y], lw=1.4) for y in M[1:]] + \
         [Line2D([], [], color=INK2, ls=sty[s][0], marker=sty[s][1], mfc="white") for s in sty]
    ax[0].legend(hs, list(M[1:]) + ["S1", "S4", "S4K"], ncol=2, loc="upper left", fontsize=8)
    panel(ax[0], "a", r"RMSE vs. $q_v$")
    s = kay["S4_durum"]
    t = np.arange(len(s["soc"])) / 3600
    e = 100 * (s["X"][:, 0] - s["soc"])
    ax[1].plot(t, e, color=COL["EKF-2RC"], lw=0.9, label="SOC error (%)")
    ax[1].plot(t, 1e3 * s["X"][:, 2] / 10, color=INK, lw=0.8, ls="--", label=r"Estimated $v_2$ (10 mV)")
    ax[1].axhline(1e3 * s["v2_gercek_ust"] / 10, color=INK2, lw=0.6, ls=":")
    ax[1].text(5.6, 1e3 * s["v2_gercek_ust"] / 10 + 1.2, "max. of true $v_2$", fontsize=8, color=INK2)
    ax[1].set(xlabel="Time (h)", ylabel="SOC error (%) / $v_2$ (10 mV)", xlim=(0, t[-1]), ylim=(-10, 78))
    b = ax[1].twinx()
    b.plot(t, s["korelasyon"], color=KATEGORIK[3], lw=0.7, alpha=0.9, label=r"corr($z$, $v_2$)")
    b.set(ylim=(-1.2, 1.05), ylabel=r"Correlation $\rho_{z,v_2}$")
    b.grid(False)
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = b.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=8, ncol=1)
    panel(ax[1], "b", r"S4, EKF-2RC with nominal $q_v$")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig8_s4_sensitivity")


# ------------------------------------------------------------------ Fig. 9 Monte Carlo + convergence (new)
def fig_mc():
    df = pd.read_csv(RES / "r1_monte_carlo.csv")
    sets = list(dict.fromkeys(df.set))
    lab = {sets[0]: "MC1\n25 °C, nominal", sets[1]: "MC2\n25 °C, cell var.",
           sets[2]: "MC3\n5 °C, 5 °C par.", sets[3]: "MC4\n5 °C, 25 °C par."}
    fig = plt.figure(figsize=(TWO, 11.5 * CM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1])
    a0 = fig.add_subplot(gs[0, :])
    w = 0.19
    for j, y in enumerate(M):
        data = [df[(df.set == s) & (df.yontem == y)].RMSE.values for s in sets]
        pos = np.arange(len(sets)) + (j - 1.5) * w
        bp = a0.boxplot(data, positions=pos, widths=w * 0.8, patch_artist=True, zorder=3,
                        medianprops=dict(color=INK, lw=1.0), whiskerprops=dict(lw=0.7, color=INK2),
                        capprops=dict(lw=0.7, color=INK2), boxprops=dict(lw=0.6, color=INK2),
                        flierprops=dict(marker="o", ms=2.5, mfc="white", mec=INK2, mew=0.6))
        for p in bp["boxes"]:
            p.set_facecolor(COL[y])
            p.set_alpha(0.85)
        a0.plot([], [], color=COL[y], lw=6, label=y)
    a0.set_xticks(range(len(sets)), [lab[s] for s in sets])
    a0.set(yscale="log", ylabel="RMSE (%)", xlim=(-0.5, len(sets) - 0.5), ylim=(0.2, 200))
    a0.axhline(1.0, color=INK2, lw=0.6, ls="--", zorder=2)
    a0.grid(axis="x", visible=False)
    a0.tick_params(axis="x", length=0)
    a0.legend(ncol=4, loc="upper left")
    panel(a0, "a", "RMSE distribution, 30 runs per set")
    a1 = fig.add_subplot(gs[1, 0])
    r1 = df[df.set == sets[0]]
    for y in M:
        r = r1[r1.yontem == y]
        a1.scatter(r.soc0_hata, r.RMSE, s=16, marker=MARK[y], color=COL[y], edgecolor="white", lw=0.3, zorder=3)
    a1.set(xlabel="Initial SOC error (%)", ylabel="RMSE (%)", yscale="log", ylim=(0.2, 100))
    panel(a1, "b", "MC1: RMSE vs. initial error")
    a2 = fig.add_subplot(gs[1, 1])
    cv = pd.read_csv(RES / "r1_yakinsama_yuk.csv")
    e0s = sorted(cv.e0.unique())
    xb = np.arange(len(e0s))
    for j, y in enumerate(M[1:]):
        r = cv[cv.yontem == y].set_index("e0").loc[e0s]
        a2.bar(xb + (j - 1) * 0.26, r.oturma_s, width=0.24, color=COL[y], label=y, zorder=3)
    a2.set_xticks(xb, [f"{e:+d}" for e in e0s])
    a2.set(xlabel="Initial SOC error (%)", ylabel="Settling time (s)", ylim=(0, 30))
    a2.grid(axis="x", visible=False)
    a2.legend(loc="upper center", ncol=3, fontsize=8)
    panel(a2, "c", "Settling into ±2 %, start during driving")
    fig.tight_layout(h_pad=0.8, w_pad=1.0)
    save(fig, "fig9_monte_carlo")


# ------------------------------------------------------------------ Fig. 10 experimental validation (new)
def fig_experiment():
    k = pd.read_pickle(RES / "calce_kayit.pkl")
    kay, ocv = k["kayit"], k["ocv"]
    fig, ax = plt.subplots(2, 2, figsize=(TWO, 11.0 * CM))
    a = ax[0, 0]
    for T, c in ((25, KATEGORIK[0]), (0, KATEGORIK[1])):
        o = ocv[T]
        a.fill_between(100 * o.soc, o.V_desarj, o.V_sarj, color=c, alpha=0.18, lw=0)
        a.plot(100 * o.soc, o.V_ort, color=c, marker="o", ms=3.5, mfc="white", lw=1.1, label=f"{T} °C (mean)")
    a.set(xlabel="SOC (%)", ylabel="OCV (V)", xlim=(0, 100))
    a.legend(loc="lower right")
    panel(a, "a", "Incremental OCV (charge/discharge mean)")
    for a, key, ttl, h in ((ax[0, 1], ("US06", 25, "E2 Baslangic -20"), "US06, 25 °C, initial estimate 60 %", "b"),
                           (ax[1, 0], ("FUDS", 0, "E1 Nominal"), "FUDS, 0 °C, 0 °C parameters", "c"),
                           (ax[1, 1], ("FUDS", 0, "E4 0 C, 25 C par."), "FUDS, 0 °C, 25 °C parameters", "d")):
        r = kay[key]
        t = np.arange(len(r["soc"])) / 3600
        if h == "b":
            a.plot(t, 100 * r["soc"], color=INK, lw=2.0, label="Reference")
            for y in M:
                a.plot(t, 100 * r["S"][y], color=COL[y], lw=1.0, ls=LS[y], label=y)
            a.set(ylabel="SOC (%)", ylim=(-25, 90))
            a.legend(ncol=2, loc="lower left", fontsize=8.5)
        else:
            a.axhspan(-2, 2, color="#eef0f3", lw=0, zorder=0)
            for y in M:
                a.plot(t, 100 * (r["S"][y] - r["soc"]), color=COL[y], lw=0.9, ls=LS[y], label=y)
            a.set(ylabel="SOC error (%)", ylim=(-12, 12))
        a.set(xlabel="Time (h)", xlim=(0, t[-1]))
        panel(a, h, ttl)
    fig.tight_layout(h_pad=0.8, w_pad=1.0)
    save(fig, "fig10_experimental_validation")


def main():
    d = F.compute()
    df = pd.read_csv(RES / "tablo_senaryo_sonuclari.csv")
    for sn, k in d["rec"].items():
        for y in M:
            r = F.an.olcutler(k["soc"], k["S"][y])["RMSE"]
            assert abs(r - df[(df.senaryo == sn) & (df.yontem == y)].RMSE.item()) < 2e-3
    shutil.copy(F.OUT / "fig1_pipeline.png", OUT / "fig1_pipeline.png")
    kay = pd.read_pickle(RES / "r1_kayit.pkl")
    fig_cycles()
    fig_profile(d)
    fig_hppc(d)
    fig_initial_error(d)
    fig_error_scenarios(d)
    fig_rmse(df)
    fig_sensitivity(kay)
    fig_mc()
    fig_experiment()
    print("written:", sorted(p.name for p in OUT.glob("fig*.png")))


if __name__ == "__main__":
    main()
