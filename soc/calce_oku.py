"""CALCE INR 18650-20R (SP20-2 / SP20-3) Arbin Excel dosyalarini tek tabloya cevirir.

Kaynak: https://calce.umd.edu/battery-data#INR  (veri_calce/acik altina acilmis .xls/.xlsx)
Cikti : veri_calce/islenmis/<ad>.pkl  (Test_Time(s), Step_Index, Current(A), Voltage(V),
        Charge_Capacity(Ah), Discharge_Capacity(Ah)); Arbin isareti: sarj +.
"""
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parent / "veri_calce"
SUT = ["Test_Time(s)", "Step_Index", "Current(A)", "Voltage(V)", "Charge_Capacity(Ah)",
       "Discharge_Capacity(Ah)"]

ADLAR = {
    "ocv_0C": "03_09_2016_SP20-3_0C_incrementalOCV.xls",
    "ocv_25C": "12_2_2015_Incremental OCV test_SP20-3.xlsx",
    "kapasite": "10_16_2015_Initial capacity_SP20-2.xls",
    "DST_0C_80": "02_24_2016_SP20-2_0C_DST_80SOC.xls",
    "DST_0C_50": "02_24_2016_SP20-2_0C_DST_50SOC.xls",
    "FUDS_0C_80": "02_25_2016_SP20-2_0C_FUDS_80SOC.xls",
    "FUDS_0C_50": "02_25_2016_SP20-2_0C_FUDS_50SOC.xls",
    "US06_0C_80": "02_26_2016_SP20-2_0C_US06_80SOC.xls",
    "US06_0C_50": "02_26_2016_SP20-2_0C_US06_50SOC.xls",
    "DST_25C_80": "11_05_2015_SP20-2_DST_80SOC.xls",
    "DST_25C_50": "11_05_2015_SP20-2_DST_50SOC.xls",
    "FUDS_25C_80": "11_06_2015_SP20-2_FUDS_80SOC.xls",
    "FUDS_25C_50": "11_09_2015_SP20-2_FUDS_50SOC.xls",
    "US06_25C_80": "11_11_2015_SP20-2_US06_80SOC.xls",
    "US06_25C_50": "11_11_2015_SP20-2_US06_50SOC.xls",
}


def oku(ad):
    out = KOK / "islenmis" / f"{ad}.pkl"
    if out.exists():
        return pd.read_pickle(out)
    x = pd.ExcelFile(KOK / "acik" / ADLAR[ad])
    parca = [x.parse(s)[SUT] for s in x.sheet_names if s.startswith("Channel")]
    d = pd.concat(parca, ignore_index=True).sort_values("Test_Time(s)").reset_index(drop=True)
    d.columns = ["t", "adim", "I", "V", "Qc", "Qd"]
    out.parent.mkdir(exist_ok=True)
    d.to_pickle(out)
    return d


if __name__ == "__main__":
    for ad in ADLAR:
        d = oku(ad)
        dt = d.t.diff().median()
        print(f"{ad:12s} n={len(d):7d} sure={d.t.iloc[-1] / 3600:6.2f} h dt={dt:.2f} s "
              f"I=[{d.I.min():.2f},{d.I.max():.2f}] V=[{d.V.min():.3f},{d.V.max():.3f}] "
              f"adimlar={sorted(d.adim.unique())}")
