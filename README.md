# Electrifying work: humanoid robots as a new source of electricity demand in Europe

Code and data to reproduce all results and figures of

> Buckley, T., Bezold, V., Rosenow, J. & Bucksteeg, M. Electrifying work: humanoid robots as a new source of electricity demand in Europe. Manuscript in preparation (2026).

The model estimates the electricity demand of humanoid robots in 32 European countries (EU-27, Bosnia and Herzegovina, North Macedonia, Norway, Serbia and the United Kingdom) from 2025 to 2060. It derives demand from the work robots take over in 20 NACE sectors and in households, with adoption calibrated to published market forecasts (Low, Medium and High scenarios), a class-based power model built on indicative measurements of four platforms at Fraunhofer IPA (see [data/README.md](data/README.md#measurements)), and charging profiles.

Release v1.0.0 is the version used in the paper.

## Quick start

Requires Python 3.12 or newer (tested with 3.13). A full run takes a few minutes on a laptop (`--quick` skips the supplementary scripts).

```bash
git clone https://github.com/fuh-energy/humanoids.git
cd humanoids
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python run_all.py          # model, sensitivity analysis, figures, numbers, supplementary scripts
python check_results.py    # checks that the numbers reproduce results/reference/
python check_results.py --manuscript   # checks the numbers printed in the paper
```

`run_all.py` downloads the TYNDP 2026 demand dashboard from ENTSO-E on the first run (see [data/README.md](data/README.md)).

## What is produced

| Output | Content | Made by |
|---|---|---|
| `figures/fig1_work.png` … `fig5_charging.png` | Figs. 1–5 of the paper | `src/humanoid_figures_analysis.py` |
| `results/numbers.json` | Every number quoted in the text (totals by year and scenario, shares, Fig. 3c statistics, evening peaks, sensitivity ranges), evening peaks compared with the 2025 ENTSO-E peak (30 study countries that are ENTSO-E members) and the TYNDP 2050 peak (EU-27), plus household charging by country: data used, end of evening housework, bedtime, share of robots charging | `run_all.py` |
| `results/humanoid_demand_by_country_annual.csv` | Demand (TWh) and fleets by country, scenario and year, 2025–2060 | `run_all.py` |
| `results/model/e2m2s_humanoid_demand.csv` | Energy, fleets, battery and charger capacity by country, scenario and 5-year step (input format for energy system models) | model |
| `results/model/e2m2s_daily_charging_shapes.csv` | Normalised daily profile of commercial (shift-coupled) charging | model |
| `results/model/e2m2s_household_charging_shapes.csv` | Household charging by country, charging rule (after evening housework, top-up after each task, bedtime, managed night and midday) and charger power: hourly share of daily energy and load per robot, local time, from HETUS time-use data. In the once-a-day rules the robot stands on its dock outside housework, so the load includes its idle-mode and switched-off draw as it occurs, and the session recharges the housework energy; a robot in a session draws at most the charger power, which also supplies its dock draw | `run_all.py` |
| `results/model/e2m2s_household_usage_profiles.csv` | Household robot usage by country for flexible charging: hourly fleet share active, share available to charge and battery-side energy use per robot (2050), local time, from HETUS time-use data | `run_all.py` |
| `results/model/e2m2s_commercial_single_shift_profiles.csv` | Single-shift commercial robots by country and charging rule (end of workday, managed): hourly share of people at paid work (HETUS) and charging load per robot (2050), local time | `run_all.py` |
| `results/model/charging_load_2050_by_country.csv` | Charging load in 2050 by country, scenario, use (commercial, household) and charging rule (MW, local time; commercial robots on working and weekend days, household robots on an average day; 2050 robot-years, the mean of the start- and end-of-year fleets, as for annual energy), used by `src/national_peaks_entsoe.py`. Rule `dock` is the draw of household robots on the dock (idle mode and switched off), which every once-a-day household rule contains | `run_all.py` |
| `results/model/sensitivity_tornado_2050_TWh.csv` | One-at-a-time sensitivity, 2050 (Fig. 4) | model |
| `results/text_numbers.json` | Further numbers quoted in the text: worker-equivalents per robot, labour-gap filling, Table 1 power by use, energy per robot-year and per replaced hour of work, charging feasibility, standby share of demand, effects of single assumptions, which forecast sets which target, operating hours, service lives, implied sales and the shift sensitivity (Supplementary Note 3) | `src/text_numbers.py` |
| `results/diffusion/`, `figures/figS_diffusion.png` | Logistic, Gompertz and Bass diffusion variants and the annual sales they imply (Supplementary Note 3, Supplementary Fig. 4) | `src/diffusion_variants.py` |
| `results/mckinsey_crosscheck.json`, `figures/figS_occupation_scores.png` | Cross-check of the occupational scores against McKinsey's physical share of work (Supplementary Note 1, Supplementary Fig. 1). Its input table is not included (see [data/README.md](data/README.md)), so `run_all.py` keeps the committed results | `src/mckinsey_crosscheck.py` |
| `results/model_log.txt`, `results/figures_log.txt` | Full printed output of both scripts, including calibration tables and checks | `run_all.py` |

The committed `results/` and `figures/` are the versions used in the paper, so they can be used without running anything.

## Repository layout

```
run_all.py                     runs everything in order
check_results.py               checks results/numbers.json and text_numbers.json against results/reference/
src/humanoid_model.py          the model: humanoidable work, adoption, robot-hours, energy, sensitivity (Fig. 4)
src/model_loader.py            load_model(): loads the model, with optional settings, for the other scripts
src/humanoid_figures_analysis.py  Figs. 1–5
src/household_charging.py      household charging profiles from HETUS time-of-day data (Fig. 5)
src/build_household_time_use.py  household task time by country from Eurostat HETUS and the OECD Time Use Database
src/activity_mix.py            activity mix of each sector (manipulation, locomotion, load handling) from US occupational data
src/global_sensitivity.py      Monte Carlo and Sobol global sensitivity analysis (Supplementary Fig. 2)
src/gsa_eu27_whiskers.py       EU-27 demand for each Monte Carlo draw (Fig. 3b whiskers)
src/diffusion_variants.py      Gompertz and Bass diffusion variants, implied sales (Supplementary Note 3)
src/mckinsey_crosscheck.py     occupational scores cross-checked against McKinsey (Supplementary Note 1)
src/text_numbers.py            further numbers quoted in the text
src/national_peaks_entsoe.py   robot charging added to national hourly load in 2025 (Supplementary Fig. 3)
src/check_entsoe_peak_2025.py  optional check of the 2025 peak-load reference against ENTSO-E Transparency Platform data
data/                          inputs, with sources and licences in data/README.md
results/                       model outputs and numbers
figures/                       paper figures
```

Settings of the model (its SETTINGS section; the defaults are the paper's, and other scripts pass other values through `load_model()` in `src/model_loader.py`): `RECENCY_WEIGHTING` (`False`, the central case, weights all market forecasts equally; `True` multiplies the weight by `RECENCY_BASE` per year of publication, the year each forecast was first published, 2 = doubling, 0.5 = halving; `run_all.py` runs the doubling and halving variants and reports them in `numbers.json`), `DIFFUSION_CURVE` (`'logistic'`, central; `'gompertz'`; `'bass'` with `BASS_Q`, used by `src/diffusion_variants.py`), `WEEKS_WORKED` (`52`: annual hours are 52 times Eurostat's weekly hours, which count only people at work, so robots also do each job's work in weeks its holder would be on leave or off sick; `src/text_numbers.py` reports 46 weeks as a sensitivity case) and replacement occupational scores (used by `src/mckinsey_crosscheck.py`).

## Global sensitivity analysis

`src/global_sensitivity.py` varies the uncertain inputs together. Adoption is treated as scenarios (Low, Medium, High = P10, P50, P90 of the weighted market forecasts); within each scenario, the script varies the assumptions used to translate global forecasts to Europe (weighting by publication year, Europe's shares of workplace and household robots, the household split assumed for UBS and Roland Berger, service life), the engineering parameters (productivity, active, idle-ready and sleep power, idle-ready share of non-working hours, shifts, charging efficiency), the household parameters (entry-level share, active power of entry-level and full-size robots, productivity, idle-ready hours, share of work taken over, cleaning rebound) and household charger power and charging rule. Each input has a triangular or uniform distribution with its mode at the central value of the model (`results/gsa/factors.csv`). Each model run recalibrates adoption with the model's own formulas and calls the model's `run_model()`; at central values it reproduces the three scenarios exactly.

```bash
python src/global_sensitivity.py --check
python src/global_sensitivity.py --n 1024 --n-all 512 --mc 2048 --workers 8
```

Outputs in `results/gsa/` and `figures/figS_global_sensitivity.png` (Sobol indices, and the Monte Carlo ranges within each scenario):

| File | Content |
|---|---|
| `sobol_medium.csv` | First-order and total Sobol indices (Saltelli sampling, `scipy.stats.sobol_indices`, 95% bootstrap intervals) for demand in 2050 and 2035 and the evening-peak addition in 2050, Medium scenario |
| `monte_carlo_{low,medium,high}.csv` | Monte Carlo of each scenario (same quasi-random draws of all inputs except adoption) |
| `monte_carlo_paths.csv` | Percentiles (5, 25, 50, 75, 95) of total demand by year and scenario from the same Monte Carlo draws; drawn in Supplementary Fig. 2c |
| `sobol_all_inputs.csv` | Sobol indices with adoption also varied (uniform between P10 and P90), for comparison; the adoption index depends on that assumed range |
| `*_samples_AB.csv`, `summary.json`, `factors.csv` | Samples, percentiles and the table of inputs |

The default settings take about an hour on two cores. `run_all.py` uses the committed results by default; `python run_all.py --gsa` reruns the analysis and `src/gsa_eu27_whiskers.py` before the figures.

## Checking the 2025 peak-load reference

The evening-peak comparison uses the 2025 coincident peak of ENTSO-E member TSOs (445,038 MW, 14 January 2025, 18:00–19:00 UTC, ENTSO-E Statistical Factsheet 2025) and, without Switzerland, Albania, Montenegro, Moldova and Kosovo, 431.4 GW for the 30 study countries that are members. `src/check_entsoe_peak_2025.py` downloads hourly actual total load for 2025 from the ENTSO-E Transparency Platform (needs `pip install entsoe-py` and an API key) and reports each country's load in that hour and the coincident peak of both perimeters. Transparency Platform load can differ from the factsheet by a few per cent.

```bash
set ENTSOE_API_KEY=...        # Windows; export ENTSOE_API_KEY=... on macOS/Linux
python src/check_entsoe_peak_2025.py
```

`src/national_peaks_entsoe.py` then adds the 2050 charging load of each country (`results/model/charging_load_2050_by_country.csv`, an average day in local time, by scenario and charging rule) to its hourly load in 2025 and reports the national and European annual peaks with and without robots, the robot load in the hour of the 2025 peak and the steepest three-hour ramps (`results/entsoe_check/national_peaks_2050_robots.csv`, `national_peaks_summary.txt`, `figures/figS_national_peaks.png`). The downloaded hourly load is not part of the repository (ENTSO-E's terms of use apply). With `results/entsoe_check/hourly_load_2025_utc.csv` in place, `run_all.py` runs this step itself and collects its numbers; without it, the committed results in `results/entsoe_check/` are used. To run it alone:

```bash
python src/national_peaks_entsoe.py
python run_all.py --figures-only   # collects its numbers
```

## Checking reproducibility

`python check_results.py` compares every number in `results/numbers.json` and `results/text_numbers.json` with the committed reference copies in `results/reference/` (the numbers of the paper) and exits with an error if any differs by more than a relative 10⁻⁶. `python check_results.py --manuscript` compares 200 numbers printed in the manuscript (abstract, introduction, Results, Discussion, Methods, Tables 1 and 2, the Fig. 4 legend, Supplementary Notes 1–3 and Supplementary Table 1) with the model output, each to the precision it is printed with.

After a fresh run on the same operating system, `git status` should also show no changed files. On another system, the figure images can differ by a few pixels (the figures use Arial where it is installed and Liberation Sans otherwise), and CSV values can differ in the last digits; the numbers themselves do not change.

The GitHub Actions workflow in `.github/workflows/reproduce.yml` does the same on Linux and Windows for every push: it installs the pinned packages in a new environment, runs `run_all.py` and `check_results.py`, and keeps the figures and results as downloadable artifacts. The global sensitivity analysis and the ENTSO-E comparison are not rerun there (the first takes about an hour, the second needs an ENTSO-E API key); their committed outputs are used.

The results were produced with Python 3.13 and the package versions pinned in `requirements.txt`, with which a run reproduces the published output files exactly. The model is deterministic (no random numbers); the global sensitivity analysis uses fixed seeds.

## Data

See [data/README.md](data/README.md) for the source, version and licence of every input. Values taken from the market reports, the IEA, the TYNDP 2026 report and other publications are entered as constants in the model, with their sources in comments and in the paper.

## Use of AI tools

The authors used Claude Opus 5.5 (Anthropic) between September and December 2026 to write and debug the Python code for the demand model and figures, among other tasks described in the paper's Methods. The authors designed the study, chose the parameter values, carried out the power measurements and drew the conclusions. They reviewed and edited all AI-assisted code and take full responsibility for it.

## Licence

Code: MIT (see `LICENSE`). Results and the authors' own parameter files: CC BY 4.0. Third-party data keep their own terms (see `data/README.md`).

## Citation

Please cite the paper and this repository (see `CITATION.cff`, or "Cite this repository" on GitHub).

Release v1.0.0, the version used in the paper, is archived at Zenodo: https://doi.org/10.5281/zenodo.25299323

Contact: Tiernan Buckley, FernUniversität in Hagen ([tiernan.buckley@fernuni-hagen.de](mailto:tiernan.buckley@fernuni-hagen.de))
