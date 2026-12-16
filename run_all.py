"""Reproduce all results and figures of "Electrifying work: humanoid robots as a new source of
electricity demand in Europe" (Buckley, Bezold, Rosenow & Bucksteeg).

Usage (from anywhere):
    python run_all.py               full run: model incl. sensitivity, figures, numbers, supplementary scripts (about 4 min)
    python run_all.py --quick        the same without the supplementary scripts (about 3 min)
    python run_all.py --figures-only reuse results/model/ from an earlier full run, redo figures and numbers
    python run_all.py --gsa          also rerun the global sensitivity analysis (about an hour on two cores; otherwise its committed
                                     results in results/gsa/ are used)

Steps
  1. Make sure the TYNDP 2026 demand dashboard is in data/tyndp/ (downloaded from ENTSO-E if missing).
  2. Unless --figures-only: build the household time use by country (src/build_household_time_use.py,
     data/compiled/household_time_use.csv) and the activity mix by sector (src/activity_mix.py, results/activity/),
     then run the model (src/humanoid_model.py): scenario results, sensitivity analysis and the CSV
     files in results/model/. Its printed output is saved to results/model_log.txt.
  With --gsa: run src/global_sensitivity.py and src/gsa_eu27_whiskers.py (results/gsa/, Supplementary Fig. 2,
     whiskers of Fig. 3a-b) before the figures.
  3. Run the figure script (src/humanoid_figures_analysis.py): figures/fig1_work.png ... fig5_charging.png.
     Its printed output is saved to results/figures_log.txt.
  4. Run the model once more with forecast weights doubling and halving per publication year (a sensitivity
     quoted in the text; the central case weights the forecasts equally).
  5. Collect the numbers quoted in the manuscript in results/numbers.json, write annual results by
     country to results/humanoid_demand_by_country_annual.csv, household charging shapes by country
     and charging rule to results/model/e2m2s_household_charging_shapes.csv and household usage profiles
     (share active, share available to charge, battery-side energy) to e2m2s_household_usage_profiles.csv.
     If results/entsoe_check/hourly_load_2025_utc.csv is present (ENTSO-E data, not redistributed), run
     src/national_peaks_entsoe.py (Supplementary Note 2 and Supplementary Fig. 3) and collect the numbers again;
     otherwise its committed results are used.
  6. Unless --quick: src/diffusion_variants.py (results/diffusion/, Supplementary Fig. 4), src/text_numbers.py
     (results/text_numbers.json) and, if its input table is present, src/mckinsey_crosscheck.py (Supplementary
     Note 1, Supplementary Fig. 1).

Then run  python check_results.py  to check that the numbers reproduce results/reference/.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import runpy
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLBACKEND", "Agg")   # no windows; figures are written to files
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "src"))
from model_loader import load_model  # noqa: E402

TYNDP_FILE = ROOT / "data" / "tyndp" / "TYNDP2026_ETM_DASHBOARD.xlsx"
ENTSOE_LOAD = ROOT / "results" / "entsoe_check" / "hourly_load_2025_utc.csv"
TYNDP_URL = "https://2026-data.entsos-tyndp-scenarios.eu/main-documents/TYNDP2026_ETM_DASHBOARD.xlsx"
TYNDP_SHA256 = "ddc07d38c1f47ad4a23669c8830367b98706c7b839ae94e1260b528f8ea7f12b"  # file used for the paper


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_tyndp():
    if not TYNDP_FILE.exists():
        print(f"Downloading the TYNDP 2026 demand dashboard from ENTSO-E ...\n  {TYNDP_URL}")
        TYNDP_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = TYNDP_FILE.with_suffix(".part")
        try:
            urllib.request.urlretrieve(TYNDP_URL, tmp)
            tmp.replace(TYNDP_FILE)
        except Exception as e:  # noqa: BLE001
            tmp.unlink(missing_ok=True)
            sys.exit(f"Download failed ({e}). Download the file by hand from {TYNDP_URL}\n"
                     f"(or https://2026.entsos-tyndp-scenarios.eu/download/) and save it as {TYNDP_FILE}")
    if sha256(TYNDP_FILE) != TYNDP_SHA256:
        print("WARNING: data/tyndp/TYNDP2026_ETM_DASHBOARD.xlsx differs from the version used for the paper "
              "(ENTSO-E may have updated it). Fig. 3c and its numbers may differ slightly.")


def build_inputs():
    """Household time use by country (src/build_household_time_use.py, from Eurostat HETUS and the OECD Time Use
    Database) and the activity mix by sector, which uses it (src/activity_mix.py, from BLS ORS and O*NET)."""
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    for script in ("build_household_time_use.py", "activity_mix.py"):
        print(f"Running src/{script} ...")
        r = subprocess.run([sys.executable, str(ROOT / "src" / script)], cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            sys.exit(f"src/{script} failed:\n{r.stderr[-2000:]}")


def run_national_peaks():
    """Robot charging added to national hourly load in 2025 (Supplementary Note 2, src/national_peaks_entsoe.py).
    Needs results/entsoe_check/hourly_load_2025_utc.csv, which is not redistributed (see data/README.md); without
    it the committed results in results/entsoe_check/ are kept. Returns True if it ran."""
    if not ENTSOE_LOAD.exists():
        print(f"Skipping src/national_peaks_entsoe.py: {ENTSOE_LOAD.relative_to(ROOT)} is not included (ENTSO-E data; "
              "see data/README.md). Committed results in results/entsoe_check/ are kept.")
        return False
    print("Running src/national_peaks_entsoe.py ...")
    r = subprocess.run([sys.executable, str(ROOT / "src" / "national_peaks_entsoe.py")], cwd=ROOT,
                       env=dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8"),
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        sys.exit(f"src/national_peaks_entsoe.py failed:\n{r.stderr[-2000:]}")
    return True


def run_model():
    print("Running the model incl. sensitivity analysis (src/humanoid_model.py) ...")
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    with open(RESULTS / "model_log.txt", "w", encoding="utf-8") as log:
        r = subprocess.run([sys.executable, str(ROOT / "src" / "humanoid_model.py")], cwd=ROOT, env=env,
                           stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f"The model failed; see {RESULTS / 'model_log.txt'}")


def run_figures():
    print("Making the figures (src/humanoid_figures_analysis.py) ...")
    sens = RESULTS / "model" / "sensitivity_tornado_2050_TWh.csv"
    if not sens.exists():
        sys.exit(f"{sens} not found: run the full model first (python run_all.py without --figures-only).")
    cwd = os.getcwd()
    os.chdir(ROOT)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            g = runpy.run_path(str(ROOT / "src" / "humanoid_figures_analysis.py"), run_name="__main__")
    finally:
        os.chdir(cwd)
    (RESULTS / "figures_log.txt").write_text(buf.getvalue(), encoding="utf-8")
    return g


def run_recency_weighting(base=2.0):
    """Model variant with forecast weights multiplied by `base` per publication year (2 = doubling, 0.5 = halving;
    sensitivities reported in the text; the central case weights the forecasts equally)."""
    print(f"Running the recency-weighting variant (x{base} per year) ...")
    M = load_model(RECENCY_WEIGHTING=True, RECENCY_BASE=base)
    return {sc: M["tot2050"][sc]["ind_twh"] + M["tot2050"][sc]["res_twh"] for sc in M["scenarios"]}


def r(x, n=3):
    return round(float(x), n)


def national_peaks():
    """Robot charging (Medium, 2050) added to hourly load in 2025, from src/national_peaks_entsoe.py (which needs
    the ENTSO-E download); read from its committed output, or None if that has not been produced."""
    f = RESULTS / "entsoe_check" / "national_peaks_2050_robots.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[d["scenario"] == "Medium"]
    agg = d["area"].str.startswith(("Europe", "EU-27"))
    out = {"countries_with_data": int((~agg).sum() / d["case"].nunique()), "by_area": {}, "median_national_increase_pct": {}}
    for (a, case), x in d.groupby(["area", "case"]):
        x = x.iloc[0]
        e = out["by_area"].setdefault(a, {"peak_2025_gw": r(x["peak_2025_mw"] / 1e3, 2), "peak_2025_utc": x["peak_2025_utc"],
                                          "robot_share_of_2025_energy_pct": r(x["robot_share_of_2025_energy_pct"], 2)})
        if a.startswith("Europe"):
            e["load_2025_at_reference_hour_gw"] = r(x["load_2025_at_reference_hour_mw"] / 1e3, 2)
        e.setdefault("evening_peak_2025_gw", r(x["evening_peak_2025_mw"] / 1e3, 2))
        e.setdefault("evening_peak_increase_pct", {})[case] = r(x["evening_peak_increase_pct"], 2)
        e.setdefault("evening_peak_increase_gw", {})[case] = r(x["evening_peak_increase_mw"] / 1e3, 2)
        e.setdefault("peak_increase_pct", {})[case] = r(x["peak_increase_pct"], 2)
        e.setdefault("peak_increase_gw", {})[case] = r(x["peak_increase_mw"] / 1e3, 2)
        if agg[x.name]:
            e.setdefault("sum_of_national_increases_gw", {})[case] = r(x["sum_of_national_increases_mw"] / 1e3, 2)
    out["median_national_evening_increase_pct"] = {}
    for case, x in d[~agg].groupby("case"):
        out["median_national_increase_pct"][case] = r(x["peak_increase_pct"].median(), 2)
        out["median_national_evening_increase_pct"][case] = r(x["evening_peak_increase_pct"].median(), 2)
    return out


def collect_numbers(g, recency_w):
    M = g["M"]
    years, res, scen = list(M["years"]), M["results"], list(M["scenarios"])
    EU27 = [c for c in M["EU27"] if c in res]
    base = M["total_baseline_twh"]

    def tot(sc, year, countries=None, parts=("ind_twh", "res_twh")):
        i = years.index(year)
        cs = countries if countries is not None else list(res)
        return sum(res[c][sc][p][i] for c in cs for p in parts)

    def fleet(sc, year):
        i = years.index(year)
        return sum(res[c][sc]["fleet_ind"][i] + res[c][sc]["fleet_res"][i] for c in res)

    sens = pd.read_csv(RESULTS / "model" / "sensitivity_tornado_2050_TWh.csv")
    el = M["electricity_twh_dict"]
    out = g["out"]
    n = {
        "version": "1.0.0",
        "europe32": {
            "demand_twh": {sc: {str(y): r(tot(sc, y)) for y in (2030, 2035, 2040, 2045, 2050, 2060)} for sc in scen},
            "share_of_2024_consumption_pct_2050": {sc: r(100 * tot(sc, 2050) / base) for sc in scen},
            "commercial_twh_2050": {sc: r(tot(sc, 2050, parts=("ind_twh",))) for sc in scen},
            "household_twh_2050": {sc: r(tot(sc, 2050, parts=("res_twh",))) for sc in scen},
            "fleet_million_yearend": {str(y): {sc: r(fleet(sc, y) / 1e6, 3) for sc in scen} for y in (2035, 2050)},
        },
        "eu27": {"demand_twh_2050": {sc: r(tot(sc, 2050, EU27)) for sc in scen},
                 # share of the final electricity demand the TYNDP 2026 projects for the EU-27 in 2050
                 "share_of_tyndp_2050_demand_pct": {sc: r(100 * tot(sc, 2050, EU27) / M["TYNDP26"]["final_2050"], 2)
                                                    for sc in scen}},
        "baseline_final_consumption_2024_twh": r(base, 1),
        "national_peaks_2025_load": national_peaks(),
        "humanoidable_share_of_employment_pct": out["humanoidable"],
        "household_active_hours_per_day_2050": out["hh_hours_2050"],
        "grid_kwh_per_robot_day": out["fig1_daily_kwh"],
        "fig3a_twh_2050_2060": {sc: list(v) for sc, v in g["A_VALS"].items()},
        "fig3c_medium_pct_of_tyndp_growth_2025_2050": {
            "median": r(100 * np.median(list(g["_rel"].values()))),
            "min": r(100 * min(g["_rel"].values())),
            "max": r(100 * max(g["_rel"].values())),
            "by_country": {k: r(100 * v) for k, v in sorted(g["_rel"].items(), key=lambda kv: -kv[1])},
        },
        "fig3c_medium_pct_of_tyndp_road_growth_2025_2050": {
            "median": r(100 * np.median(list(g["_rel_road"].values()))),
        },
        "fig3c_medium_pct_of_tyndp_datacentre_growth_2025_2050": {
            k: (r(v) if isinstance(v, float) else v) for k, v in g["DC_CMP"].items()
        },
        "medium_2050_demand_pct_of_current_consumption_by_country": {
            c: r(100 * tot("Medium", 2050, [c]) / el[c]) for c in sorted(res, key=lambda c: -tot("Medium", 2050, [c]) / el[c])
        },
        "evening_peak_addition_gw_2050": out["peaks"],
        "evening_peak_comparison_2050": out["peak_comparison"],
        "household_charging": out["charging"],
        "commercial_charging": out["commercial_charging"],
        "household_slow_charger": out["household_slow_charger"],
        # household fleet in 2050 and its charger capacity (all chargers at once), Discussion
        "household_charger_capacity_2050": {sc: {"fleet_million": r(sum(res[c][sc]["fleet_res"][years.index(2050)] for c in res) / 1e6, 2),
                                                 **{f"gw_at_{kw:g}_kw": r(sum(res[c][sc]["fleet_res"][years.index(2050)] for c in res) * kw / 1e6, 1)
                                                    for kw in (1.0, 2.0)}} for sc in scen},
        "recency_weighting_demand_twh_2050": {k: {sc: r(v) for sc, v in d_.items()} for k, d_ in recency_w.items()},
        "sensitivity_medium_2050_twh": {
            row["label"]: [r(row["Medium_low_TWh"], 1), r(row["Medium_high_TWh"], 1)] for _, row in sens.iterrows()
        },
    }
    # EU-27 aggregate for Fig. 3c (sum of humanoid growth over sum of TYNDP growth)
    hum = g["hum"]
    n["fig3c_medium_pct_of_tyndp_growth_2025_2050"]["eu27"] = r(
        100 * sum(hum(k, "Medium", "ind_twh") + hum(k, "Medium", "res_twh") for k in g["EU27"])
        / g["TY_TOT"].reindex(g["eu_codes"]).sum())
    (RESULTS / "numbers.json").write_text(json.dumps(n, indent=1, ensure_ascii=False), encoding="utf-8")

    rows = []
    for c in sorted(res):
        for sc in scen:
            d = res[c][sc]
            for i, y in enumerate(years):
                rows.append({"country": c, "scenario": sc, "year": y,
                             "commercial_twh": d["ind_twh"][i], "household_twh": d["res_twh"][i],
                             "fleet_commercial": d["fleet_ind"][i], "fleet_household": d["fleet_res"][i]})
    pd.DataFrame(rows).to_csv(RESULTS / "humanoid_demand_by_country_annual.csv", index=False, float_format="%.6g")

    # Household charging shapes by country and charging rule (input for energy system models such as osE2M2s)
    rows = []
    for c in sorted(g["COUNTRY_PROF"]):
        info = g["COUNTRY_INFO"][c]
        for kw, prof in g["COUNTRY_PROF"][c].items():
            for rule, x in prof.items():
                hourly = x.reshape(24, 6).mean(axis=1)
                for hr in range(24):
                    rows.append({"country": c, "rule": rule, "charger_kw": kw, "hour_local": hr,
                                 "utc_offset_winter": g["HCH"].UTC_OFFSET[c],
                                 "share_of_daily_energy": hourly[hr] / hourly.sum(),
                                 "load_kw_per_robot_2050": hourly[hr], "time_use_data": info["data"]})
    pd.DataFrame(rows).to_csv(RESULTS / "model" / "e2m2s_household_charging_shapes.csv", index=False, float_format="%.6g")

    # Household usage profiles by country (input for flexible charging): fleet share active (robots away from
    # the charger), share available to charge (all others, as in the top-up rule) and battery-side energy use
    rows = []
    for c in sorted(g["COUNTRY_USE"]):
        a, e = g["COUNTRY_USE"][c]
        a_h, e_h = a.reshape(24, 6).mean(axis=1), e.reshape(24, 6).sum(axis=1)
        for hr in range(24):
            rows.append({"country": c, "hour_local": hr, "utc_offset_winter": g["HCH"].UTC_OFFSET[c],
                         "share_active": a_h[hr], "share_available_to_charge": 1 - a_h[hr],
                         "battery_kwh_per_robot_2050": e_h[hr], "share_of_daily_battery_energy": e_h[hr] / e_h.sum(),
                         "time_use_data": g["COUNTRY_INFO"][c]["data"]})
    pd.DataFrame(rows).to_csv(RESULTS / "model" / "e2m2s_household_usage_profiles.csv", index=False, float_format="%.6g")

    # Single-shift commercial robots by country and charging rule (kW per robot, 2050, local time)
    rows = []
    for (c, rule), x in sorted(g["COM_PROF"].items()):
        hourly = x.reshape(24, 6).mean(axis=1)
        work = g["WORK"][c].reshape(24, 6).mean(axis=1)
        for hr in range(24):
            rows.append({"country": c, "rule": rule, "hour_local": hr, "utc_offset_winter": g["HCH"].UTC_OFFSET[c],
                         "share_at_paid_work": work[hr], "load_kw_per_robot_2050": hourly[hr],
                         "share_of_daily_energy": hourly[hr] / hourly.sum()})
    pd.DataFrame(rows).to_csv(RESULTS / "model" / "e2m2s_commercial_single_shift_profiles.csv", index=False, float_format="%.6g")

    # National charging load in 2050 by scenario and charging rule (MW, local time; commercial for working and weekend
    # days, household for an average day; 2050 robot-years, as for annual energy), for comparison with national hourly
    # load (src/national_peaks_entsoe.py)
    rows = []
    for c in sorted(g["COUNTRY_PROF"]):
        for sc in scen:
            fleet = res[c][sc]["ry_res"][M["idx_2050"]]
            for kw, prof in g["COUNTRY_PROF"][c].items():
                for rule, x in prof.items():
                    if rule.startswith("managed") and kw != 1.0:
                        continue
                    for hr, v in enumerate(x.reshape(24, 6).mean(axis=1)):
                        rows.append({"country": c, "scenario": sc, "use": "household", "rule": rule, "day": "all", "charger_kw": kw,
                                     "hour_local": hr, "load_mw": v * fleet / 1e3})
            # draw on the dock (idle mode and switched off), contained in every once-a-day household rule above
            for hr, v in enumerate(g["DOCK"][c].reshape(24, 6).mean(axis=1)):
                rows.append({"country": c, "scenario": sc, "use": "household", "rule": "dock", "day": "all", "charger_kw": 0,
                             "hour_local": hr, "load_mw": v * fleet / 1e3})
            for rule, _ in g["COM_RULES"]:
                for day in ("working", "weekend"):
                    for hr, v in enumerate(g["commercial_local"](c, sc, rule, day).reshape(24, 6).mean(axis=1)):
                        rows.append({"country": c, "scenario": sc, "use": "commercial", "rule": rule, "day": day,
                                     "charger_kw": g["M"]["CHARGER_KW"]["industrial"], "hour_local": hr, "load_mw": v * 1e3})
    pd.DataFrame(rows).to_csv(RESULTS / "model" / "charging_load_2050_by_country.csv", index=False, float_format="%.6g")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures-only", action="store_true", help="skip the model run, reuse results/model/")
    ap.add_argument("--gsa", action="store_true", help="also run the global sensitivity analysis (about an hour on two cores)")
    ap.add_argument("--quick", action="store_true", help="skip the supplementary scripts (text numbers, diffusion "
                    "variants and implied sales, McKinsey cross-check; about 2 min)")
    a = ap.parse_args()
    t0 = time.time()
    (RESULTS / "model").mkdir(parents=True, exist_ok=True)
    ensure_tyndp()
    if not a.figures_only:
        build_inputs()
        run_model()
    if a.gsa:   # before the figures: Fig. 3a-b whiskers and Supplementary Fig. 2 read results/gsa/
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
        print("Running the global sensitivity analysis (src/global_sensitivity.py) ...")
        r = subprocess.run([sys.executable, str(ROOT / "src" / "global_sensitivity.py"), "--n", "1024", "--n-all", "512", "--mc", "2048"],
                           cwd=ROOT, env=env)
        if r.returncode != 0:
            sys.exit("The global sensitivity analysis failed.")
        print("Running src/gsa_eu27_whiskers.py ...")
        if subprocess.run([sys.executable, str(ROOT / "src" / "gsa_eu27_whiskers.py")], cwd=ROOT, env=env).returncode != 0:
            sys.exit("src/gsa_eu27_whiskers.py failed.")
    g = run_figures()
    recency_w = {"doubling_per_year": run_recency_weighting(2.0), "halving_per_year": run_recency_weighting(0.5)}
    n = collect_numbers(g, recency_w)
    if run_national_peaks():         # reads the charging load that collect_numbers writes; then collect again
        n = collect_numbers(g, recency_w)
    d = n["europe32"]["demand_twh"]
    print("\nHumanoid electricity demand, 32 countries (TWh/yr):")
    for sc in d:
        print(f"  {sc:12s} 2050: {d[sc]['2050']:6.1f}   2060: {d[sc]['2060']:6.1f}")
    if not a.quick:
        for script in ("diffusion_variants.py", "text_numbers.py", "mckinsey_crosscheck.py"):
            if script == "mckinsey_crosscheck.py" and not (ROOT / "data" / "activity" / "ms_vs_mckinsey_occupation_groups.csv").exists():
                print("Skipping src/mckinsey_crosscheck.py: data/activity/ms_vs_mckinsey_occupation_groups.csv is not included "
                      "(Morgan Stanley and McKinsey values; see data/README.md). Committed results are kept.")
                continue
            print(f"Running src/{script} ...")
            r = subprocess.run([sys.executable, str(ROOT / "src" / script)], cwd=ROOT,
                               env=dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8"),
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if r.returncode != 0:
                sys.exit(f"src/{script} failed:\n{r.stderr[-2000:]}")
    print(f"\nDone in {time.time() - t0:.0f} s. Figures in figures/, numbers in results/numbers.json.")
    print("Next: python check_results.py")


if __name__ == "__main__":
    main()
