# SOC estimation of Li-ion cells under EV driving profiles: CC vs. EKF vs. UKF

Code accompanying the article

> Özçelik, S. T. A. *Simulation-Based Comparative Analysis of Coulomb Counting, EKF and UKF for Lithium-Ion
> Battery SOC Estimation under Electric Vehicle Driving Profiles with Experimental Validation.*
> Engineering Perspective (under review).

The workflow generates cell current profiles from a backward-facing C-segment EV model (NEDC, FTP-75 and a
synthetic hilly route), applies them to a reference cell (2RC ECM + one-state hysteresis, SOC- and
temperature-dependent parameters), identifies 1RC/2RC estimator models from a simulated HPPC test and compares
Coulomb counting (CC), EKF-1RC, EKF-2RC and UKF-2RC in controlled error scenarios, Monte Carlo runs and a
process-noise sensitivity study. The estimators are also validated on the public CALCE INR 18650-20R data set
(FUDS and US06 at 0 °C and 25 °C).

## Structure

| Path | Content |
|---|---|
| `ortak/` | vehicle (road load), IPMSM motor and inverter loss models, battery pack (Rint), driving cycles |
| `ortak/batarya.py` | OCV–SOC function of the reference cell (15-point PCHIP table) and pack model |
| `soc/sonuclar/r1_arac_parametreleri.json` | vehicle and pack parameters used in the article |
| `soc/hucre_modeli.py` | reference ("true") cell model and virtual sensors |
| `soc/kestiriciler.py` | CC, EKF (1RC/2RC) and UKF (2RC) |
| `soc/tanilama.py` | simulated HPPC test and nonlinear least-squares identification |
| `soc/analiz.py` | scenarios S1–S5, S4K and the 25 °C Monte Carlo analysis |
| `soc/analiz_r1.py` | cycle-specific runs, extended Monte Carlo, S4 sensitivity, convergence sweep, thermal check, operation counts |
| `soc/calce_oku.py`, `soc/calce_analiz.py` | experimental validation on the CALCE INR 18650-20R data |
| `soc/ep_figures*.py`, `soc/ep_pipeline.py` | figures of the article |
| `soc/sonuclar/` | result tables (CSV/JSON) produced by the scripts |

(File and variable names are partly in Turkish: *hucre* = cell, *kestirici* = estimator, *tanilama* =
identification, *senaryo* = scenario, *sonuclar* = results, *cevrim* = driving cycle.)

## Requirements

Python ≥ 3.10 with `numpy`, `scipy`, `pandas`, `matplotlib`, `xlrd` and `openpyxl`.

## Reproduction

```bash
cd soc
python analiz.py          # scenarios S1–S5/S4K + Monte Carlo at 25 °C
python analiz_r1.py       # additional analyses (about 10 min on 6 cores)
python analiz_r1.py yakinsama  # convergence sweep started during driving
python analiz_r1.py islem      # operation counts per time step
python get_calce.py       # downloads the CALCE INR 18650-20R files (~65 MB) into veri_calce/
python calce_analiz.py    # experimental validation
python ep_figures_r1.py   # figures
```

## Data

The CALCE battery data are provided by the Center for Advanced Life Cycle Engineering, University of Maryland
(https://calce.umd.edu/battery-data) and are not redistributed here; `get_calce.py` downloads the files used in
the study. Please cite the data set as requested by CALCE.

## License

MIT (see `LICENSE`).
