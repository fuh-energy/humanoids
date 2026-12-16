"""Check that a run reproduces the published numbers.

Default: compares every number in results/numbers.json and results/text_numbers.json (written by run_all.py) with
the committed reference copies in results/reference/ (relative tolerance 1e-6, so last-digit differences between
operating systems pass). Exit code 0 if everything matches, 1 otherwise. This is what the GitHub workflow runs.

    python check_results.py               # reproduction check against results/reference/
    python check_results.py --manuscript  # compare the numbers printed in the manuscript with the model output

The manuscript check (MANUSCRIPT below) lists numbers as printed in the paper (manuscript version of 16 December
2026, with the changes handed over that day after the household time-use rebuild), each with the tolerance its rounding
allows, and the output it comes from: N = results/numbers.json, T = results/text_numbers.json, D =
results/diffusion/summary.json, K = results/mckinsey_crosscheck.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EPS = 1e-9
SC = ("Low", "Medium", "High")


def _leaves(d, path=()):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _leaves(v, path + (str(k),))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from _leaves(v, path + (str(i),))
    else:
        yield path, d


def check_reference(rtol=1e-6, atol=1e-6):
    fails, n_checked = [], 0
    for name in ("numbers.json", "text_numbers.json"):
        new_f, ref_f = ROOT / "results" / name, ROOT / "results" / "reference" / name
        if not new_f.exists():
            sys.exit(f"results/{name} not found: run  python run_all.py  first.")
        new = dict(_leaves(json.loads(new_f.read_text(encoding="utf-8"))))
        ref = dict(_leaves(json.loads(ref_f.read_text(encoding="utf-8"))))
        for k in sorted(set(new) | set(ref)):
            a, b = ref.get(k, "<missing>"), new.get(k, "<missing>")
            n_checked += 1
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
                ok = abs(a - b) <= atol + rtol * abs(a)
            else:
                ok = a == b
            if not ok:
                fails.append((name, "/".join(k), a, b))
    for name, k, a, b in fails[:50]:
        print(f"NO {name}: {k}: reference {a}, this run {b}")
    print(f"{n_checked - len(fails)} of {n_checked} values reproduce results/reference/.")
    sys.exit(1 if fails else 0)


# ---------------------------------------------------------------------------------------------------------------
# Numbers printed in the manuscript: (where, label, path or function of the outputs, printed value, tolerance)
# ---------------------------------------------------------------------------------------------------------------
def _hh_share(sc):
    return lambda O: 100 - O["T"]["commercial_share_of_demand_2050_pct"][sc]


def _ratio(variant, sc, year):
    return lambda O: O["D"][variant][sc]["demand_twh"][year] / O["D"]["logistic"][sc]["demand_twh"][year]


EV = ("N", "evening_peak_addition_gw_2050")
NP = ("N", "national_peaks_2025_load", "by_area", "Europe (study countries with data)")
TY = ("N", "evening_peak_comparison_2050", "tyndp_2050_eu27")
MANUSCRIPT = []
for sc, v in zip(SC, (44, 126, 265)):
    MANUSCRIPT.append(("Abstract/Results", f"Demand 2050, 32 countries, {sc} (TWh)", ("N", "europe32", "demand_twh", sc, "2050"), v, 0.5))
for sc, v in zip(SC, (1.5, 4.3, 9.1)):
    MANUSCRIPT.append(("Results", f"Share of 2024 consumption, {sc} (%)", ("N", "europe32", "share_of_2024_consumption_pct_2050", sc), v, 0.05))
MANUSCRIPT += [
    ("Results", "Demand 2035, Medium (TWh)", ("N", "europe32", "demand_twh", "Medium", "2035"), 1.4, 0.05),
    ("Abstract/Results", "Sweden's final consumption 2024 (TWh)", ("T", "medium_2050_twh_vs_sweden", "sweden_final_consumption_2024_twh"), 124.7, 0.05),
    ("Results", "Humanoidable share of employment (%)", ("N", "humanoidable_share_of_employment_pct"), 39.5, 0.05),
    ("Results", "Humanoidable share, agriculture (%)", ("T", "humanoidable_share_by_sector_pct", "Agriculture, forestry and fishing"), 62, 0.5),
    ("Results", "Humanoidable share, accommodation and food (%)", ("T", "humanoidable_share_by_sector_pct", "Accommodation and food service activities"), 53, 0.5),
    ("Results", "Humanoidable share, construction (%)", ("T", "humanoidable_share_by_sector_pct", "Construction"), 52, 0.5),
    ("Results", "Humanoidable share, manufacturing, Netherlands (%)", ("T", "manufacturing_humanoidable_range_pct", "Netherlands"), 37, 0.5),
    ("Results", "Humanoidable share, manufacturing, Bosnia and Herzegovina (%)", ("T", "manufacturing_humanoidable_range_pct", "Bosnia and Herzegovina"), 55, 0.5),
    ("Results", "Robot work, Medium (% of employment)", ("T", "targets_2050_pct", "Medium", "employment"), 21.0, 0.05),
    ("Results", "Robot work, Low (% of employment)", ("T", "targets_2050_pct", "Low", "employment"), 9.0, 0.05),
    ("Results/Discussion", "Robot work reachable by 2050, High (% of employment)", ("T", "high_employment_reachable_pct"), 38.3, 0.05),
    ("Results/Discussion", "Morgan Stanley forecast (% of employment)", ("T", "forecast_shares_2050", "Morgan Stanley (Apr 2025)", "employment_pct"), 46.3, 0.05),
    ("Results", "EU labour force decline 2025-2050 (%)", ("T", "labour_force_decline_2025_2050_pct"), 7.5, 0.05),
]
for sc, v in zip(SC, (66, 33, 20)):
    MANUSCRIPT.append(("Results", f"Robot work filling labour gaps, {sc} (%)", ("T", "labour_gap_2050", sc, "gap_filled_pct_of_robot_work"), v, 0.5))
for sc, v in zip(SC, (5.6, 19.9, 46.6)):
    MANUSCRIPT.append(("Results", f"Households with a robot 2050, {sc} (%)", ("T", "targets_2050_pct", sc, "households"), v, 0.05))
for sc, v in zip(SC, (17, 44, 75)):
    MANUSCRIPT.append(("Results", f"Household saturation, {sc} (%)", ("T", "household_saturation_pct", sc), v, 0.5))
MANUSCRIPT += [
    ("Results", "Household robots 2050, Medium (million)", ("T", "fleet_million_2050", "Medium", "household"), 48, 0.5),
    ("Results", "Household robots 2050, High (million)", ("T", "fleet_million_2050", "High", "household"), 112, 0.5),
    ("Results", "Commercial robots 2050, Medium (million)", ("T", "fleet_million_2050", "Medium", "commercial"), 45, 0.5),
    ("Results", "Commercial robots 2050, High (million)", ("T", "fleet_million_2050", "High", "commercial"), 87, 0.5),
    ("Results", "Household robot working hours 2050 (h/day)", ("N", "household_active_hours_per_day_2050"), 3.7, 0.05),
    ("Results", "Household share of demand, Medium (%)", _hh_share("Medium"), 41, 0.5),
    ("Results", "Household share of demand, High (%)", _hh_share("High"), 48, 0.5),
    ("Results", "Household robot, kWh per year 2050", ("T", "grid_kwh_per_robot_year_2050", "Medium", "household"), 1200, 5),
    ("Intro/Table 2", "Commercial robot, kWh per year 2050 ('about 1,740')", ("T", "grid_kwh_per_robot_year_2050", "Medium", "commercial"), 1740, 5),
    ("Table 2", "Commercial robot, kWh per year 2050, High", ("T", "grid_kwh_per_robot_year_2050", "High", "commercial"), 1610, 5),
    ("Results", "kWh per replaced hour of human work", ("T", "commercial_kwh_per_replaced_human_hour_2050_medium"), 0.8, 0.05),
    ("Results", "Value of a EUR 0.10/kWh price difference on the housework energy ('about EUR 70' a year)", ("T", "household_saving_eur_per_0.10_spread"), 70, 5),
    ("Methods", "Housework energy recharged per session, at the battery ('about 1.7 kWh'; 1.9 kWh from the grid)", ("T", "household_session_kwh_battery_2050_medium"), 1.7, 0.05),
    ("Results/Table 1", "Grid energy, heavy industry, two shifts (kWh/day)", ("N", "grid_kwh_per_robot_day", "Heavy industry (2 shifts)"), 6.9, 0.05),
    ("Table 1", "Grid energy, services, 1.5 shifts (kWh/day)", ("N", "grid_kwh_per_robot_day", "Services (1.5 shifts)"), 4.4, 0.05),
    ("Table 1", "Grid energy, offices, one shift (kWh/day)", ("N", "grid_kwh_per_robot_day", "Offices (1 shift)"), 2.9, 0.05),
    ("Results/Table 1", "Grid energy, household (kWh/day)", ("N", "grid_kwh_per_robot_day", "Household (2050 mean)"), 3.3, 0.05),
    ("Results", "TYNDP growth in final demand, EU-27, 2025-2050 (TWh)", ("T", "tyndp_eu27_growth_2025_2050_twh", "final"), 1696, 0.5),
    ("Results", "TYNDP growth, transport (TWh)", ("T", "tyndp_eu27_growth_2025_2050_twh", "transport"), 903, 0.5),
    ("Results", "TYNDP growth, industry (TWh)", ("T", "tyndp_eu27_growth_2025_2050_twh", "industry"), 418, 0.5),
]
for sc, v in zip(SC, (2, 6, 13)):
    MANUSCRIPT.append(("Results", f"Humanoids as % of TYNDP growth, EU-27, {sc}", ("T", "comparisons", sc, "pct_of_tyndp_growth_total"), v, 0.5))
DC = ("N", "fig3c_medium_pct_of_tyndp_datacentre_growth_2025_2050")
FG = ("N", "fig3c_medium_pct_of_tyndp_growth_2025_2050")
PC = ("N", "medium_2050_demand_pct_of_current_consumption_by_country")
MANUSCRIPT += [
    ("Results", "Humanoids as % of 2050 TYNDP demand, EU-27, Medium", ("N", "eu27", "share_of_tyndp_2050_demand_pct", "Medium"), 2.5, 0.05),
    ("Results/Intro", "TYNDP data-centre growth, EU-27 (TWh)", DC + ("eu27_dc_growth_twh",), 379, 0.5),
    ("Results/Intro", "Humanoids as % of data-centre growth, EU-27, Medium", DC + ("eu27_pct",), 28, 0.5),
    ("Results/Intro", "Humanoids as % of data-centre growth, EU-27, High", ("T", "comparisons", "High", "pct_of_tyndp_dc_growth"), 59, 0.5),
    ("Results", "Increase on current demand, Romania (%)", PC + ("Romania",), 10.9, 0.05),
    ("Results", "Increase on current demand, lowest of NO/FI/SE/LU (%)", lambda O: min(O["N"][PC[1]][c] for c in ("Norway", "Finland", "Sweden", "Luxembourg")), 1.0, 0.05),
    ("Results", "Increase on current demand, highest of NO/FI/SE/LU (%)", lambda O: max(O["N"][PC[1]][c] for c in ("Norway", "Finland", "Sweden", "Luxembourg")), 1.8, 0.05),
    ("Results", "Humanoids as % of national TYNDP growth, median", FG + ("median",), 7.3, 0.05),
    ("Results", "... lowest EU country", FG + ("min",), 2, 0.5),
    ("Results", "... highest EU country", FG + ("max",), 22, 0.5),
    ("Results", "... EU-27 as a whole", FG + ("eu27",), 6, 0.5),
    ("Results", "Humanoids as % of national data-centre growth, median", DC + ("median_pct",), 36, 0.5),
    ("Results", "Countries compared for data centres", DC + ("n_countries",), 22, 0),
    ("Results", "Countries where humanoids exceed data-centre growth", DC + ("n_above_100",), 5, 0),
    ("Results/Fig. 3d", "Household demand 2050, Medium (TWh)", ("N", "europe32", "household_twh_2050", "Medium"), 52, 0.5),
    ("Results/Fig. 4", "Productivity range, low end (TWh)", ("N", "sensitivity_medium_2050_twh", "Commercial robot productivity θ (1.125 / 0.5)", "0"), 101, 0.5),
    ("Results/Fig. 4", "Productivity range, high end (TWh)", ("N", "sensitivity_medium_2050_twh", "Commercial robot productivity θ (1.125 / 0.5)", "1"), 163, 0.5),
    ("Abstract/Results", "Optimised 10 W standby, Medium (TWh)", ("T", "single_assumption_effects_2050", "optimised_10W_standby_all", "medium_twh"), 105, 0.5),
    ("Results", "Global sensitivity, Medium 2050, 5th percentile (TWh)", ("T", "global_sensitivity", "demand_2050_twh_p5_p95", "Medium", "0"), 90, 0.5),
    ("Results", "Global sensitivity, Medium 2050, 95th percentile (TWh)", ("T", "global_sensitivity", "demand_2050_twh_p5_p95", "Medium", "1"), 198, 0.5),
    ("Methods", "Inputs varied together within each scenario", ("T", "global_sensitivity", "inputs_varied_within_scenarios"), 27, 0),
    ("Methods", "Sobol model runs, Medium", ("T", "global_sensitivity", "sobol_medium_model_runs"), 29696, 0),
    ("Methods", "Sum of first-order indices, Medium 2050 demand", ("T", "global_sensitivity", "sum_S1_medium_demand_2050"), 0.93, 0.005),
    ("Methods", "Sobol model runs, all inputs incl. adoption", ("T", "global_sensitivity", "sobol_all_inputs_model_runs"), 15360, 0),
    ("Methods", "Total index of adoption, all-inputs analysis", ("T", "global_sensitivity", "adoption_ST_demand_2050"), 0.85, 0.005),
    ("Results", "Sobol S1, publication-year weighting ('about a quarter')", ("T", "global_sensitivity", "S1_medium_demand_2050", "publication_year_weighting"), 0.25, 0.03),
    ("Results", "Sobol S1, Europe's shares ('more than a third', checked as 0.33-0.40)", ("T", "global_sensitivity", "S1_medium_demand_2050", "europe_shares"), 0.365, 0.035),
    ("Results", "Sobol S1, productivity ('about a sixth')", ("T", "global_sensitivity", "S1_medium_demand_2050", "productivity"), 0.167, 0.02),
    ("Results", "Sobol S1, largest measured power state ('2% or less')", ("T", "global_sensitivity", "S1_medium_demand_2050", "measured_power_states_max"), 0.01, 0.01),
    ("Results/Suppl. Note 3", "Gompertz/logistic 2050 demand, Medium ('+3%')", _ratio("gompertz", "Medium", "2050"), 1.03, 0.005),
    ("Results/Suppl. Note 3", "Gompertz/logistic 2040 demand, Medium ('more than doubles', checked as 2-3)", _ratio("gompertz", "Medium", "2040"), 2.5, 0.5),
    ("Suppl. Note 3", "Bass q = 0.3, Medium 2050 (TWh)", ("D", "bass_q0.3", "Medium", "demand_twh", "2050"), 84, 0.5),
    ("Suppl. Note 3", "Bass q = 0.5, Medium 2050 (TWh)", ("D", "bass_q0.5", "Medium", "demand_twh", "2050"), 216, 0.5),
    ("Results/Fig. 5", "Commercial addition to the evening peak, Medium (GW)", EV + ("Medium|After evening housework, 1 kW", "0"), 12.4, 0.05),
    ("Results", "Household addition after housework, 1 kW, Medium (GW)", EV + ("Medium|After evening housework, 1 kW", "1"), 13, 0.5),
    ("Results", "Household addition after housework, 2 kW, Medium (GW)", EV + ("Medium|After evening housework, 2 kW", "1"), 16, 0.5),
    ("Results", "Total addition after housework, 1 kW, Medium (GW)", EV + ("Medium|After evening housework, 1 kW", "2"), 25, 0.5),
    ("Results", "Total addition after housework, 2 kW, Medium (GW)", EV + ("Medium|After evening housework, 2 kW", "2"), 29, 0.5),
    ("Results", "EU-27 addition, 1 kW, Medium (GW)", TY + ("addition_gw", "Medium|After evening housework, 1 kW"), 22, 0.5),
    ("Results", "EU-27 addition, 2 kW, Medium (GW)", TY + ("addition_gw", "Medium|After evening housework, 2 kW"), 25, 0.5),
    ("Results/Abstract", "Share of the TYNDP 2050 peak, 1 kW (%)", TY + ("share_of_peak_pct", "Medium|After evening housework, 1 kW"), 2.6, 0.05),
    ("Results/Abstract", "Share of the TYNDP 2050 peak, 2 kW (%)", TY + ("share_of_peak_pct", "Medium|After evening housework, 2 kW"), 2.9, 0.05),
    ("Results", "TYNDP 2050 peak, EU-27 (GW)", TY + ("reference_peak_gw",), 851, 0.5),
    ("Results", "Household robots charging at the peak, after housework, 1 kW (%)", ("N", "household_charging", "share_charging_at_peak_europe_pct", "After evening housework, 1 kW"), 22, 0.5),
    ("Results", "Household addition, top-up after each task, 1 kW (GW)", EV + ("Medium|Top-up after each task, 1 kW", "1"), 9, 0.5),
    ("Results", "Household draw on the dock at the peak, managed charging ('about 4 GW')", EV + ("Medium|Managed (23:00–06:00)", "1"), 4, 0.5),
    ("Results", "Total addition, bedtime charging, 1 kW ('about 17 GW')", EV + ("Medium|At bedtime, 1 kW", "2"), 17, 0.5),
    ("Results", "Total addition, managed charging ('about 16 GW')", EV + ("Medium|Managed (23:00–06:00)", "2"), 16, 0.5),
    ("Results", "Household addition, 0.5 kW chargers (GW)", ("N", "household_slow_charger", "household_addition_at_peak_gw_2050", "Medium"), 8, 0.5),
    ("Results", "0.5 kW chargers: hours to recharge the housework energy", ("N", "household_slow_charger", "hours_to_recharge_housework_energy"), 4.5, 0.05),
    ("Results/Discussion", "Peak at bedtime, Medium (GW)", ("N", "household_charging", "medium_profile_peak_GW", "At bedtime"), 33, 0.5),
    ("Results", "Peak with managed night charging, Medium (GW)", ("N", "household_charging", "medium_profile_peak_GW", "Managed (23:00–06:00)"), 21, 0.5),
    ("Results", "Peak with managed midday charging, Medium (GW)", ("N", "household_charging", "medium_profile_peak_GW", "Managed, midday (10:00–16:00)"), 30, 0.5),
    ("Table 2", "Commercial, end of workday, Medium (GW)", ("N", "commercial_charging", "peak_gw_2050", "Medium", "End of workday"), 15, 0.5),
    ("Table 2", "Commercial, managed, Medium (GW)", ("N", "commercial_charging", "peak_gw_2050", "Medium", "Managed (23:00–06:00)"), 9, 0.5),
    ("Methods", "Single-shift robots, share of the commercial fleet (%)", ("N", "commercial_charging", "single_shift_share_of_commercial_fleet_pct"), 51, 0.5),
    ("Methods", "Single-shift robots, share of commercial demand (%)", ("N", "commercial_charging", "single_shift_share_of_commercial_energy_pct"), 34, 0.5),
    ("Methods", "Demand 2050 with 46 working weeks, smallest change across scenarios ('6–7% lower', %)",
     lambda O: max(v["change_pct"] for v in O["T"]["weeks_worked_46_2050"].values()), -6, 0.5),
    ("Methods", "Demand 2050 with 46 working weeks, largest change across scenarios ('6–7% lower', %)",
     lambda O: min(v["change_pct"] for v in O["T"]["weeks_worked_46_2050"].values()), -7, 0.5),
    ("Methods", "Recharge limit, two-shift sectors, lowest (h/day)",
     lambda O: min(v["max_feasible_h_per_day"] for v in O["T"]["charging_feasibility_two_shift_2kw"].values()), 16.4, 0.05),
    ("Methods", "Recharge limit, two-shift sectors, highest (h/day)",
     lambda O: max(v["max_feasible_h_per_day"] for v in O["T"]["charging_feasibility_two_shift_2kw"].values()), 16.5, 0.05),
    ("Suppl. Note 2", "29 countries, evening peak increase, managed (GW)", NP + ("evening_peak_increase_gw", "Managed (23:00–06:00)"), 14.1, 0.05),
    ("Suppl. Note 2", "29 countries, evening peak increase, after housework 1 kW (GW)", NP + ("evening_peak_increase_gw", "After evening housework, 1 kW"), 19.8, 0.05),
    ("Suppl. Note 2", "29 countries, evening peak increase, after housework 2 kW (GW)", NP + ("evening_peak_increase_gw", "After evening housework, 2 kW"), 23.2, 0.05),
    ("Suppl. Note 2", "National evening peak increase, median, managed (%)", ("N", "national_peaks_2025_load", "median_national_evening_increase_pct", "Managed (23:00–06:00)"), 3.4, 0.05),
    ("Suppl. Note 2", "National evening peak increase, median, 1 kW (%)", ("N", "national_peaks_2025_load", "median_national_evening_increase_pct", "After evening housework, 1 kW"), 3.7, 0.05),
    ("Suppl. Note 2", "National evening peak increase, median, 2 kW (%)", ("N", "national_peaks_2025_load", "median_national_evening_increase_pct", "After evening housework, 2 kW"), 4.6, 0.05),
    ("Suppl. Note 2", "Morning peak increase, midday window (GW)", NP + ("peak_increase_gw", "Managed, midday (10:00–16:00)"), 18.2, 0.05),
    ("Suppl. Note 2", "Morning peak increase, night window (GW)", NP + ("peak_increase_gw", "Managed (23:00–06:00)"), 12.7, 0.05),
    ("Suppl. Note 2", "National annual peak increase, median, midday window (%)", ("N", "national_peaks_2025_load", "median_national_increase_pct", "Managed, midday (10:00–16:00)"), 4.2, 0.05),
    ("Suppl. Note 2", "National annual peak increase, median, night window (%)", ("N", "national_peaks_2025_load", "median_national_increase_pct", "Managed (23:00–06:00)"), 3.2, 0.05),
    ("Discussion", "Household charger capacity, 1 kW, Medium (GW)", ("N", "household_charger_capacity_2050", "Medium", "gw_at_1_kw"), 48, 0.5),
    ("Discussion", "Household charger capacity, 2 kW, Medium (GW)", ("N", "household_charger_capacity_2050", "Medium", "gw_at_2_kw"), 95, 0.5),
    ("Suppl. Note 3", "Commercial operating hours per year ('about 2,800')", ("T", "service_life", "commercial_operating_hours_per_year_2050", "Medium"), 2800, 50),
    ("Suppl. Note 3", "Operating hours over six years ('about 17,000')", ("T", "service_life", "commercial_lifetime_operating_hours_central_medium"), 17000, 500),
    ("Suppl. Note 3", "Fleet-weighted service life (years)", ("T", "service_life", "fleet_weighted_life_years_2050_medium"), 8, 0.5),
    ("Results/Suppl. Note 3", "Sales 2050, Medium, central (million)", ("T", "implied_sales", "Medium", "sales_2050_million", "central"), 19, 0.5),
    ("Results/Suppl. Note 3", "Sales 2050, Medium, longer lives (million)", ("T", "implied_sales", "Medium", "sales_2050_million", "long"), 17, 0.5),
    ("Results/Suppl. Note 3", "Sales 2050, Medium, shorter lives (million)", ("T", "implied_sales", "Medium", "sales_2050_million", "short"), 22, 0.5),
    ("Suppl. Note 3", "Commercial sales 2050, Medium (million)", ("T", "implied_sales", "Medium", "sales_2050_commercial_household_million_central", "0"), 10, 0.5),
    ("Suppl. Note 3", "Household sales 2050, Medium (million)", ("T", "implied_sales", "Medium", "sales_2050_commercial_household_million_central", "1"), 9, 0.5),
    ("Suppl. Note 3", "Year Medium sales first exceed the car mean", ("T", "implied_sales", "Medium", "first_year_above_car_mean", "central"), 2048, 0),
    ("Suppl. Note 3", "Car registrations, mean 2007-2025 (million)", ("T", "car_market_million_per_year", "mean_2007_2025"), 13.7, 0.05),
    ("Suppl. Note 3", "Car registrations, minimum (million)", ("T", "car_market_million_per_year", "min"), 11.3, 0.05),
    ("Results/Suppl. Note 3", "Car registrations, maximum (million)", ("T", "car_market_million_per_year", "max"), 16.0, 0.05),
    ("Suppl. Note 3", "Sales with 50% more shifts, lives fixed (million)", ("T", "shift_sensitivity_medium_2050", "1.5", "sales_million_life_fixed"), 16, 0.5),
    ("Suppl. Note 3", "Sales with 25% fewer shifts, lives fixed (million)", ("T", "shift_sensitivity_medium_2050", "0.75", "sales_million_life_fixed"), 23, 0.5),
    ("Suppl. Note 3", "Sales with 50% more shifts, lives scaled to hours (million)", ("T", "shift_sensitivity_medium_2050", "1.5", "sales_million_life_scaled_to_hours"), 18, 0.5),
    ("Suppl. Note 3", "Sales with 25% fewer shifts, lives scaled to hours (million)", ("T", "shift_sensitivity_medium_2050", "0.75", "sales_million_life_scaled_to_hours"), 20, 0.5),
    ("Suppl. Note 3", "Largest change in demand with the shift variants ('less than 2 TWh', checked as 0-2)",
     lambda O: max(abs(O["T"]["shift_sensitivity_medium_2050"][m]["demand_twh"] - O["T"]["shift_sensitivity_medium_2050"]["1.0"]["demand_twh"]) for m in ("0.75", "1.5")), 1, 1),
    ("Abstract/Discussion", "Optimised 10 W standby, reduction in demand ('a sixth', checked as 15-18%)",
     lambda O: -O["T"]["single_assumption_effects_2050"]["optimised_10W_standby_all"]["change_pct"], 16.7, 1.7),
]
# Household time use and robot working hours (Results, Table 1, Methods, Supplementary Table 1)
HT = ("T", "household_time_use")
MANUSCRIPT += [
    ("Methods", "Household robot working hours 2035 (h/day)", HT + ("active_h_per_day", "2035"), 2.8, 0.05),
    ("Table 1", "Household robot working hours 2050, lowest country (h/day)", HT + ("active_h_per_day_2050_range", "0"), 2.6, 0.05),
    ("Table 1", "Household robot working hours 2050, highest country (h/day)", HT + ("active_h_per_day_2050_range", "1"), 5.2, 0.05),
    ("Table 1", "Household robot waiting time 2050 (h/day; 15% of working time)",
     lambda O: 0.15 * O["N"]["household_active_hours_per_day_2050"], 0.6, 0.05),
    ("Methods", "Housework and care per person (h/day)", HT + ("housework_h_per_person_day",), 2.7, 0.05),
    ("Methods", "Adults per household", HT + ("adults_per_household",), 1.8, 0.05),
    ("Methods", "Household work taken over, 2026 (%)", HT + ("taken_over_pct", "2026"), 25, 0.5),
    ("Methods", "Household work taken over, 2031 (%)", HT + ("taken_over_pct", "2031"), 35, 0.5),
    ("Methods/Suppl. Table 1", "Household work taken over, 2050, central (%)", HT + ("taken_over_pct", "2050"), 52, 0.5),
    ("Suppl. Table 1/Fig. 4", "Household work taken over, 2050, lower bound (%)", HT + ("taken_over_pct_2050_range", "0"), 35, 0.5),
    ("Suppl. Table 1/Fig. 4", "Household work taken over, 2050, upper bound (%)", HT + ("taken_over_pct_2050_range", "1"), 54, 0.5),
]
# Table 2 cells not quoted elsewhere
for sc, v in zip(SC, (2, 9, 40)):
    MANUSCRIPT.append(("Table 2", f"Demand 2040, {sc} (TWh)", ("N", "europe32", "demand_twh", sc, "2040"), v, 0.5))
for sc, v in zip(SC, (30, 74, 139)):
    MANUSCRIPT.append(("Table 2", f"Commercial demand 2050, {sc} (TWh)", ("N", "europe32", "commercial_twh_2050", sc), v, 0.5))
for sc, v in zip(("Low", "High"), (14, 126)):
    MANUSCRIPT.append(("Table 2", f"Household demand 2050, {sc} (TWh)", ("N", "europe32", "household_twh_2050", sc), v, 0.5))
for sc, v in zip(("Low", "High"), (1200, 1200)):
    MANUSCRIPT.append(("Table 2", f"Household robot, kWh per year 2050, {sc}", ("T", "grid_kwh_per_robot_year_2050", sc, "household"), v, 5))
for sc, (lo, hi) in zip(("Low", "High"), ((31, 66), (200, 349))):
    MANUSCRIPT.append(("Table 2", f"Global sensitivity, {sc} 2050, 5th percentile (TWh)", ("T", "global_sensitivity", "demand_2050_twh_p5_p95", sc, "0"), lo, 0.5))
    MANUSCRIPT.append(("Table 2", f"Global sensitivity, {sc} 2050, 95th percentile (TWh)", ("T", "global_sensitivity", "demand_2050_twh_p5_p95", sc, "1"), hi, 0.5))
for sc, v in zip(SC, (38, 107, 224)):
    MANUSCRIPT.append(("Table 2", f"EU-27 demand 2050, {sc} (TWh)", ("N", "eu27", "demand_twh_2050", sc), v, 0.5))
MANUSCRIPT.append(("Table 2", "Humanoids as % of data-centre growth, EU-27, Low", ("T", "comparisons", "Low", "pct_of_tyndp_dc_growth"), 10, 0.5))
_T2_RULES = ("After evening housework, 1 kW", "After evening housework, 2 kW", "Top-up after each task, 1 kW", "At bedtime, 1 kW", "Managed (23:00–06:00)")
for sc, vals in (("Low", (9, 9, 8, 6, 6)), ("Medium", (None, None, 22, None, None)), ("High", (54, 63, 46, 34, 33))):
    for rule, v in zip(_T2_RULES, vals):
        if v is not None:
            MANUSCRIPT.append(("Table 2", f"Evening-peak addition, {sc}, {rule} (GW)", EV + (f"{sc}|{rule}", "2"), v, 0.5))
for sc, vals in (("Low", (0.9, 1.0, 0.6)), ("Medium", (None, None, 1.6)), ("High", (5.5, 6.4, 3.3))):
    for rule, v in zip(("After evening housework, 1 kW", "After evening housework, 2 kW", "Managed (23:00–06:00)"), vals):
        if v is not None:
            MANUSCRIPT.append(("Table 2", f"EU-27 share of the TYNDP 2050 peak, {sc}, {rule} (%)", TY + ("share_of_peak_pct", f"{sc}|{rule}"), v, 0.05))
# Fig. 4 caption: parameters not shown (Medium, TWh between the two bounds)
SN = ("N", "sensitivity_medium_2050_twh")
for key, v in (("Wheeled share in mixed sectors (+20 / -20 percentage points)", 1.3), ("Power when switched off (0 / 5 W)", 2.0),
               ("Household cleaning rebound (+0% / +44%)", 2.0), ("Driving power, wheeled service class (0.27 / 0.35 kW)", 2.2),
               ("Robot shifts per day (x1.5 / x0.75)", 3.0), ("Health and social work robots ready outside working hours (0 / 100%)", 4.6)):
    MANUSCRIPT.append(("Fig. 4", f"Range not shown: {key.split(' (')[0]} (TWh)",
                       lambda O, k=key: abs(O["N"][SN[1]][k][1] - O["N"][SN[1]][k][0]), v, 0.051))
# Supplementary Note 1: McKinsey cross-check (results/mckinsey_crosscheck.json, kept when its input table is absent)
MK = lambda run, sc: ("K", "runs", run, "scenarios", sc, "twh_2050")
MANUSCRIPT += [
    ("Suppl. Note 1", "McKinsey, all physical work, Medium 2050 (TWh)", MK("McKinsey, all physical work", "Medium"), 128, 0.5),
    ("Suppl. Note 1", "McKinsey, excl. social-emotional, Medium 2050 (TWh)", MK("McKinsey, physical work excl. social-emotional", "Medium"), 126, 0.5),
    ("Suppl. Note 1", "McKinsey, all physical work, High 2050 (TWh)", MK("McKinsey, all physical work", "High"), 244, 0.5),
    ("Suppl. Note 1", "McKinsey, excl. social-emotional, High 2050 (TWh)", MK("McKinsey, physical work excl. social-emotional", "High"), 213, 0.5),
    ("Suppl. Note 1", "Largest change in a country's share of demand ('not more than 0.9 points')",
     lambda O: max(v["max_country_share_change_pp"] for run in O["K"]["runs"].values() for v in run["scenarios"].values()), 0.45, 0.45),
]


def _get(O, path):
    if callable(path):
        return path(O)
    d = O[path[0]]
    for k in path[1:]:
        d = d[int(k)] if isinstance(d, list) else d[k]
    return d


def check_manuscript():
    O = {"N": json.loads((ROOT / "results" / "numbers.json").read_text(encoding="utf-8")),
         "T": json.loads((ROOT / "results" / "text_numbers.json").read_text(encoding="utf-8")),
         "D": json.loads((ROOT / "results" / "diffusion" / "summary.json").read_text(encoding="utf-8")),
         "K": json.loads((ROOT / "results" / "mckinsey_crosscheck.json").read_text(encoding="utf-8"))}
    fails = 0
    print(f"{'':3s}{'Value':72s}{'text':>9s}{'model':>11s}")
    for where, label, path, expected, tol in MANUSCRIPT:
        try:
            got = float(_get(O, path))
        except (KeyError, IndexError, TypeError, ValueError):
            print(f"NO {label[:72]:72s}{expected:9g}{'missing':>11s}   [{where}]")
            fails += 1
            continue
        ok = abs(got - expected) <= tol + EPS
        fails += not ok
        print(f"{'ok' if ok else 'NO'} {label[:72]:72s}{expected:9g}{got:11.3f}" + ("" if ok else f"   <-- differs [{where}]"))
    print(f"\n{len(MANUSCRIPT) - fails} of {len(MANUSCRIPT)} values match the manuscript.")
    sys.exit(1 if fails else 0)


def main():
    try:  # Windows consoles: avoid UnicodeEncodeError for labels such as θ
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    if "--manuscript" in sys.argv[1:]:
        check_manuscript()
    check_reference()


if __name__ == "__main__":
    main()
