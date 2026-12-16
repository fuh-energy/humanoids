# %% [markdown]
# # Humanoid robot electricity demand, Europe-32: scenario model
#
# Part of the reproducibility repository for the paper; run via run_all.py from the repository root.
#
# **What the model does**
# 1. *Industrial/commercial work.* For every country x NACE sector, the humanoidable share of jobs H
#    (Morgan Stanley occupational scores applied to Eurostat lfsa_eisn2) caps how much work robots can
#    take on. A calibrated S-curve gives the share of employment substituted each year; x employment x
#    annual hours = substituted human hours.
# 2. *Robot-hours.* Robot active hours = substituted human hours / robot productivity θ (a robot working
#    at 0.75x human pace needs 1.33 robot-hours per human-hour). Fleet = robot active hours / annual
#    operating hours per robot (shifts x human hours, max 20 h/day).
# 3. *Energy.* Working power of four robot classes built from measured standing, locomotion and idle power
#    (Fraunhofer IPA), weighted by each sector's activity mix; time outside work is spent ready (idle/damping
#    mode) or switched off on the charger; all divided by the charging efficiency. Households: adopting
#    households x a daily duty cycle derived from time-use data (HETUS).
# 4. *Scenarios* are calibrated to the market reports (P10/P50/P90 of their implied Europe-32 2035 and 2050
#    fleets), so Low/Medium/High are explicit, traceable targets.
# 5. *Sensitivity* (tornado): one bottom-up parameter at a time, holding the adoption targets fixed.
#
# Run as a script (python src/humanoid_model.py, done by run_all.py), it prints the calibration and results and
# writes results/model/. Other scripts load it with load_model() from src/model_loader.py, optionally with other
# SETTINGS (below); loading computes everything up to the central results but writes nothing.

# %%
import os
import numpy as np
import pandas as pd

# --- FILES & DIRECTORIES ---
# Paths are relative to the repository root: run from there (python run_all.py, or python src/humanoid_model.py).
HOUSEHOLD_FILE = "data/eurostat/estat_household.csv"            # Eurostat lfst_hhnhtych (households by composition)
LABOUR_FILE = "data/compiled/nace_labor_data.csv"                # employment and weekly hours by country x NACE
ISCO_NACE_FILE = "data/eurostat/lfsa_eisn2.csv"                  # Eurostat lfsa_eisn2 (employment by ISCO-08 x NACE)
TIME_USE_FILE = "data/compiled/household_time_use.csv"           # time per person on household tasks by country
                                                                 # (written by src/build_household_time_use.py)
WEEKEND_FILE = "data/eurostat/lfsa_qoe_3b3_isco.xlsx"            # Eurostat lfsa_qoe_3b3 (weekend work by occupation)
ACTIVITY_FILE = "results/activity/activity_mix_robot_by_sector.csv"   # written by src/activity_mix.py
for _f in (HOUSEHOLD_FILE, LABOUR_FILE, ISCO_NACE_FILE, TIME_USE_FILE, WEEKEND_FILE, ACTIVITY_FILE):
    if not os.path.exists(_f):
        raise FileNotFoundError(f"Input file not found: {_f} (working directory: {os.getcwd()}). "
                                "Run from the repository root, e.g. python run_all.py")
OUT_DIR = "results/model"

# --- SETTINGS ---
# The defaults are those of the paper. load_model(**settings) in src/model_loader.py passes other values in
# SETTINGS before this file runs (publication-year weighting, diffusion curve, alternative occupational scores).
_DEFAULTS = {
    'RECENCY_WEIGHTING': False,      # all forecasts weighted equally (paths of one report still split); True: weight
                                     # multiplied by RECENCY_BASE per year of first publication (sensitivity input)
    'RECENCY_BASE': 2.0,             # 2 = doubling, 0.5 = halving per year
    'DIFFUSION_CURVE': 'logistic',   # 'logistic' (central), 'gompertz' (same 2035 and 2050 anchors), 'bass' (2035
                                     # anchor only, imitation coefficient BASS_Q; 2050 then follows from the curve)
    'BASS_Q': 0.4,
    'ISCO_OPTIONALITY': None,        # replacement occupational scores (src/mckinsey_crosscheck.py); None: Morgan Stanley
    'ISCO_OPTIONALITY_OVERRIDES': None,
    'WEEKS_WORKED': 52,              # annual hours = weekly hours x this. Eurostat's weekly hours count only people at
                                     # work, so 52 means robots also do each job's work in weeks its holder would be on
                                     # leave or off sick; src/text_numbers.py reports 46 as a sensitivity case
}
SETTINGS = globals().get('SETTINGS') or {}
if set(SETTINGS) - set(_DEFAULTS):
    raise KeyError(f"Unknown settings: {sorted(set(SETTINGS) - set(_DEFAULTS))}")
_S = {**_DEFAULTS, **SETTINGS}
RECENCY_WEIGHTING, RECENCY_BASE = _S['RECENCY_WEIGHTING'], _S['RECENCY_BASE']
DIFFUSION_CURVE, BASS_Q = _S['DIFFUSION_CURVE'], _S['BASS_Q']
WEEKS_WORKED = _S['WEEKS_WORKED']

years = np.arange(2025, 2061)
idx_2050 = int(np.where(years == 2050)[0][0])

# %%
# =====================================================================================
# 1. POWER MODEL
#    Four robot classes with state powers measured at the grid side of the charger at Fraunhofer IPA
#    (Supplementary Table 2), so charging losses are included: (standing, locomotion, idle-ready) in kW.
#    Working power per sector weights the states by the sector's activity mix (results/activity, from BLS ORS
#    and O*NET, src/activity_mix.py) and its class mix, with a real-world adjustment factor on the measured work
#    states and increments for arm motion, load handling and onboard computing that the measurements did not cover.
#    Cross-check: current legged platforms draw 5-8.5 W/kg in typical operation (battery capacity and runtime,
#    disclosures, measurements); the full-size class works at about 6-7.5 W/kg.
# =====================================================================================
POWER_CLASSES = {
    'wheeled_ind':  (0.348, 0.380, 0.15),   # AgiBot G2 (wheeled base) measured
    'legged_full':  (0.274, 0.400, 0.15),   # Dobot Atom Max standing; walking between Dobot (0.333) and the
                                            # Unitree G1 scaled to 65 kg (0.49-0.53); idle between the Unitree G1
                                            # (0.10, measured) and Dobot damping mode (0.20, measured)
    'wheeled_svc':  (0.235, 0.310, 0.15),   # Neura MiPa standing and driving (measured)
    'legged_light': (0.154, 0.272, 0.104),  # Unitree G1 measured (35 kg); 1X NEO 842 Wh / 4 h = 0.23 kW at the grid
}
CLASS_MEASURED_ETA = 0.90        # measured values are grid-side; converted to battery side with this efficiency
POWER_INCREMENTS_KW = {'arm': 0.040, 'load': 0.090}   # arm motion and load handling (not measured)
# Onboard computing is in the measurements at the load it ran during the tests (remote control, no autonomous
# perception or AI models; computers idle). CLASS_COMP_KW adds the extra draw of running them while working and
# waiting: full-size legged and both wheeled classes carry Thor-class computers (NVIDIA Jetson Thor 40-130 W;
# AgiBot G2: Thor T5000; NEURA MiPa Research: Thor) or comparable (Dobot Atom Max: RTX 5000 Ada Embedded, up to
# 115 W, plus Intel i9), plus memory, processor and cooling: 100 W. Light legged robots: 70 W (Thor T4000 class for
# smaller batteries; today Jetson Orin NX, 10-40 W, Unitree G1 EDU). Household robots get the same as industrial
# robots of the same class. Range 0.6-1.6x (60-160 W full-size).
CLASS_COMP_KW = {'wheeled_ind': 0.100, 'legged_full': 0.100, 'wheeled_svc': 0.100, 'legged_light': 0.070}
WAIT_SHARE = 0.15                # standing between tasks, as a share of working hours, at standing power
CLASS_MIX = {                    # share of each sector's robots by class (assumption)
    'Manufacturing': {'wheeled_ind': 0.7, 'legged_full': 0.3},
    'Electricity, gas, steam and air conditioning supply': {'wheeled_ind': 0.5, 'legged_full': 0.5},
    'Transportation and storage': {'wheeled_ind': 0.5, 'legged_full': 0.5},
    'Agriculture, forestry and fishing': {'legged_full': 1.0}, 'Mining and quarrying': {'legged_full': 1.0},
    'Water supply; sewerage, waste management and remediation activities': {'legged_full': 1.0},
    'Construction': {'legged_full': 1.0},
}
for _s in ('Wholesale and retail trade; repair of motor vehicles and motorcycles', 'Accommodation and food service activities',
           'Administrative and support service activities', 'Human health and social work activities',
           'Arts, entertainment and recreation', 'Other service activities'):
    CLASS_MIX[_s] = {'wheeled_svc': 0.6, 'legged_full': 0.4}
for _s in ('Information and communication', 'Financial and insurance activities', 'Real estate activities',
           'Professional, scientific and technical activities', 'Public administration and defence; compulsory social security',
           'Education', 'Activities of extraterritorial organisations and bodies'):
    CLASS_MIX[_s] = {'wheeled_svc': 0.7, 'legged_full': 0.3}
HH_WHEELED_SHARE = 0.2           # household robots: 20% wheeled; legged split by 'hh_light_share'
HH_ACTIVITY_ROW = 'Households (robot share of HETUS tasks, 2050)'
# HOUSEHOLD WORK: robot active hours per household are derived like commercial robot-hours:
#   h_act(c, t) = adults_per_household(c) x sum_k time_per_person(c, k) x share_k(t) / theta_home + HH_EXTRA_ACTIVE_H
# time_per_person: mean time per person (averaged over all persons and days) on task k, from TIME_USE_FILE
# adults_per_household: Eurostat household composition (one adult = 1, couple = 2, other = OTHER_HH_ADULTS)
# share_k(t): share of the time on task k that robots can take over
#   2026, 2031: Lehdonvirta, Shi, Hertog et al. (2023, PLOS ONE) expert Delphi, 5- and 10-year means (survey 2020-21)
#   2050:       Hertog et al. (2023, Technol. Forecast. Soc. Change) Table 1, mean of the Frey & Osborne, Nomura
#               Research Institute and UK ONS scores of the matched paid occupations (long-run technical potential)
#   shopping:   0.10 in all years — automated mostly through delivery and online ordering, not by a humanoid
# Idle-ready time (res_idle_h in BASE_PARAMS) covers presence tasks such as companionship and voice instruction.
OTHER_HH_ADULTS = 3.0             # adults in households that are neither one adult nor a couple
HH_EXTRA_ACTIVE_H = 0.3           # home-monitoring patrols (0.2 h) and supervised teaching (0.1 h), h/day
HH_TASKS = ['kitchen', 'cleaning', 'laundry', 'shopping', 'childcare', 'adult_care', 'pets_garden']
# Hertog et al. (2023) Table 1 scores (Frey & Osborne, NRI, ONS) of the tasks mapped to our categories
HERTOG_SCORES = {'cooking': (0.800, 0.458, 0.617), 'dishwashing': (0.770, 0.920, 0.692),
                 'cleaning': (0.660, 0.995, 0.681), 'laundry': (0.760, 0.889, 0.662),
                 'gardening': (0.760, 0.362, 0.486), 'pet_care': (0.593, 0.108, 0.525),
                 'childcare': (0.084, 0.003, 0.558), 'adult_care': (0.520, 0.060, 0.538)}
def _hertog(i):
    g = (lambda k: float(np.mean(HERTOG_SCORES[k]))) if i is None else (lambda k: HERTOG_SCORES[k][i])
    return {'kitchen': (g('cooking') + g('dishwashing')) / 2, 'cleaning': g('cleaning'), 'laundry': g('laundry'),
            'shopping': 0.10, 'childcare': g('childcare'), 'adult_care': g('adult_care'),
            'pets_garden': (g('gardening') + g('pet_care')) / 2}
# Lehdonvirta et al. (2023) Table 2, % of time automatable (kitchen = cooking & dishwashing; laundry = laundry &
# ironing/folding; childcare = physical care & interacting; pets_garden = pet care & gardening)
def _delphi(v):
    return {'kitchen': (v['cooking'] + v['dishes']) / 200, 'cleaning': v['cleaning'] / 100,
            'laundry': (v['laundry'] + v['ironing']) / 200, 'shopping': 0.10,
            'childcare': (v['phys_child'] + v['interact_child']) / 200, 'adult_care': v['adult'] / 100,
            'pets_garden': (v['pets'] + v['garden']) / 200}
HH_SHARES = {
    'delphi_5y': _delphi({'cooking': 32.48, 'dishes': 33.29, 'cleaning': 33.55, 'laundry': 28.65, 'ironing': 30.68,
                          'phys_child': 12.32, 'interact_child': 14.72, 'adult': 23.77, 'pets': 21.09, 'garden': 27.17}),
    'delphi_10y': _delphi({'cooking': 46.05, 'dishes': 46.89, 'cleaning': 46.18, 'laundry': 42.95, 'ironing': 43.52,
                           'phys_child': 20.77, 'interact_child': 22.25, 'adult': 34.77, 'pets': 31.68, 'garden': 39.63}),
    'hertog_mean': _hertog(None), 'hertog_fo': _hertog(0), 'hertog_nri': _hertog(1), 'hertog_ons': _hertog(2),
}
charge_efficiency = 0.90
BATTERY_KWH = 2.3                             # Figure AI F.03 battery (Figure AI, F.03 Battery Development, 2025)
CHARGER_KW = {'industrial': 2.0, 'residential': 1.0}   # 2 kW: F.03 recharge limit (Figure AI 2025); 1 kW: assumed household
MAX_ROBOT_HOURS = 20 * 365                    # Barclays: 5 h work + 1 h recharge cycles -> 20 h/day
USABLE_PACK_FRACTION = 0.85                   # usable share of the 2.3 kWh pack (authors' assumption)
# Charging feasibility: daily working hours a must satisfy a (1 + waiting share) + E_day(a) / charger_kW <= 24 h
# (E_day = grid-side daily energy). Operating hours are capped at this limit (see feasible_active_hours).
ROBOT_PRODUCTIVITY = 0.75                     # θ; Barclays illustrates 0.5 and 1.0; MS and Citi assume 1:1
ANNUAL_EFFICIENCY_GAIN = 0.0                  # yearly decline in active kW (0 = constant hardware)

# All bottom-up parameters in one place; the tornado varies them one at a time
BASE_PARAMS = {
    'theta': ROBOT_PRODUCTIVITY,
    # household idle-ready (standing by, joints powered) h/day; outside it ready or switched off (hh_off_h below)
    'res_idle_h': 1.0,
    # commercial idle-ready time outside work as a share of working hours (start-up, handover, on call); asleep
    # (docked) otherwise
    'idle_work_share': 0.10,
    'theta_home': ROBOT_PRODUCTIVITY, 'hh_share_2050': 'hertog_mean',
    'charge_eff': charge_efficiency, 'shifts_mult': 1.0, 'eff_gain': ANNUAL_EFFICIENCY_GAIN,
    'hh_rebound': 0.0,   # extra robot cleaning time relative to the human time replaced (rebound)
    'k_field': 1.15,          # real-world adjustment factor on measured work states (battery runtimes of G1, G2, Dobot: 0.97-1.25)
    'walk_full_kw': 0.400,    # locomotion, full-size legged class (grid side)
    'drive_svc_kw': 0.310,    # driving, wheeled service class (grid side): MiPa measured; range 0.27-0.35
    'inc_mult': 1.0,          # multiplier on arm and load increments
    'comp_mult': 1.0,         # multiplier on CLASS_COMP_KW (extra onboard AI computing while working)
    'idle_mult': 1.0,         # multiplier on class idle-ready power
    'hh_light_share': 0.3,    # share of light (30-40 kg) legged robots in households
    # Time outside work is 'ready' (switched on, motors unpowered, ready within seconds: idle/damping mode,
    # measured 0.10-0.20 kW; Fraunhofer IPA) or 'off' (switched off on the charger). An energy-optimised ready
    # standby is not established yet (Fraunhofer IPA, pers. comm.); its share is a sensitivity case.
    'std_opt': 0.0,           # share of robots with an energy-optimised ready standby (0 = today's technology)
    'ready_opt_kw': 0.010,    # optimised ready standby: listening, network, computer asleep, battery management
    'off_kw': 0.002,          # switched off on the charger (charger and battery management)
    'hh_off_h': 12.0,         # hours per day a household robot is switched off (night, nobody needs it)
    'hh_care_ready': 0.2,     # share of households that keep the robot ready instead (e.g. care needs)
    # share of health and social work robots kept ready outside working hours (round-the-clock settings such
    # as hospitals and residential care); the rest switch off. Varied 0-100%.
    'health_ready': 0.5,
    # shift of the wheeled share in sectors that mix wheeled and full-size legged robots (CLASS_MIX is an
    # assumption based on terrain: flat floors favour wheels); varied +/-0.2
    'wheeled_shift': 0.0,
}
# commercial sectors where robots stay ready outside working hours (share of robots, from BASE_PARAMS); others switch off
COM_READY = {'Human health and social work activities': 'health_ready'}


def com_ready(sector, P):
    k = COM_READY.get(sector)
    return float(P[k]) if k else 0.0
TORNADO_RANGES = {   # (low-demand value, high-demand value)
    'theta':           (1.125, 0.5, 'Commercial robot productivity θ (1.125 / 0.5)'),
    'theta_home':      (0.9, 0.6,   'Household robot productivity (0.9 / 0.6)'),
    'hh_share_2050':   ('delphi_10y', 'hertog_fo', None),   # label with the shares taken over: set after the time use
    'charge_eff':      (0.95, 0.85, 'Charging efficiency (95% / 85%)'),
    'shifts_mult':     (1.5, 0.75,  'Robot shifts per day (x1.5 / x0.75)'),
    'eff_gain':        (0.01, -0.01, 'Active-power trend (-1%/yr / +1%/yr)'),
    # Rebound: with robot vacuums, total cleaning time rose by 44% after 15-18 months (189% during the trial);
    # Vrain, Bieser & Wilson, Energy Build. 353, 116920 (2026). Applied to the cleaning task only.
    'hh_rebound':      (0.0, 0.44,  'Household cleaning rebound (+0% / +44%)'),
    'k_field':         (1.0, 1.3,     'Real-world adjustment factor on measured power (1.0 / 1.3)'),
    'walk_full_kw':    (0.333, 0.53,  'Walking power, full-size legged class (0.33 / 0.53 kW)'),
    'drive_svc_kw':    (0.27, 0.35,   'Driving power, wheeled service class (0.27 / 0.35 kW)'),
    'inc_mult':        (0.5, 2.0,     'Arm and load increments (x0.5 / x2)'),
    'comp_mult':       (0.6, 1.6,     'Onboard AI computing (x0.6 / x1.6: 60 / 160 W full-size)'),
    'idle_mult':       (0.67, 1.33,   'Ready (idle or damping) power (x0.67 / x1.33)'),
    'hh_light_share':  (0.6, 0.0,     'Light legged household robots (60% / 0%)'),
    'idle_work_share': (0.0, 0.5,     'Idle-ready time of commercial robots (0 / 50% of working time)'),
    'std_opt':         (1.0, 0.0,     'Optimised ready standby, 10 W (all robots / none)'),
    'hh_off_h':        (16.0, 8.0,    'Household robot switched off (16 / 8 h per day)'),
    'hh_care_ready':   (0.0, 0.5,     'Households keeping the robot ready instead (0 / 50%)'),
    'off_kw':          (0.0, 0.005,   'Power when switched off (0 / 5 W)'),
    'health_ready':    (0.0, 1.0,     'Health and social work robots ready outside working hours (0 / 100%)'),
    'wheeled_shift':   (0.2, -0.2,    'Wheeled share in mixed sectors (+20 / -20 percentage points)'),
}

# %%
# =====================================================================================
# 2. SECTOR PARAMETERS
#    wave   : adoption wave (MS start years: early 2028 / mid 2036 / late 2040)
#    H      : long-run humanoidable share of employment, Europe-32 pooled; set in section 4 from ISCO_NACE_FILE
#             (country values in H_BY_COUNTRY)
#    shifts : robot operating hours as a multiple of human annual hours
# =====================================================================================
SECTOR_PARAMS = {
    'Agriculture, forestry and fishing':                                   ('early', None, 1.25),
    'Mining and quarrying':                                                ('early', None, 2.0),
    'Manufacturing':                                                       ('early', None, 2.0),
    'Electricity, gas, steam and air conditioning supply':                 ('mid', None, 2.0),
    'Water supply; sewerage, waste management and remediation activities': ('early', None, 2.0),
    'Construction':                                                        ('early', None, 1.25),
    'Transportation and storage':                                          ('mid', None, 2.0),
    'Wholesale and retail trade; repair of motor vehicles and motorcycles':('mid', None, 1.5),
    'Accommodation and food service activities':                           ('early', None, 1.5),
    'Administrative and support service activities':                       ('early', None, 1.5),
    'Human health and social work activities':                             ('mid', None, 1.5),
    'Arts, entertainment and recreation':                                  ('late', None, 1.5),
    'Other service activities':                                            ('mid', None, 1.5),
    'Information and communication':                                       ('late', None, 1.0),
    'Financial and insurance activities':                                  ('late', None, 1.0),
    'Real estate activities':                                              ('late', None, 1.0),
    'Professional, scientific and technical activities':                   ('late', None, 1.0),
    'Public administration and defence; compulsory social security':       ('late', None, 1.0),
    'Education':                                                           ('late', None, 1.0),
    'Activities of extraterritorial organisations and bodies':             ('late', None, 1.0),
}
# NACE T (households as employers: domestic cleaners, carers) is deliberately not modelled as
# industrial substitution: that work is what household robots do, so it is covered by the
# residential channel.
EXCLUDED_SECTORS = ['Activities of households as employers; undifferentiated goods- and '
                    'services-producing activities of households for own use']

# ADOPTION WAVE SHAPE: relative share of H realised by 2050 in mid/late waves vs early wave
# (Morgan Stanley start years 2028 / 2036 / 2040; Fraunhofer IPA (2026) rates machine tending and
# picking as the least demanding use cases, truck loading the most demanding)
WAVE_SHAPE = {'early': 1.0, 'mid': 0.75, 'late': 0.35}
# Long-run ceiling as a share of H, so scenarios keep diverging after 2050
LONG_RUN_CEILING = {'Low': 0.6, 'Medium': 0.85, 'High': 1.0}
# TRAJECTORY SHAPE: 2035 level as a share of the 2050 level. Reports imply 2035 installed bases of
# 0.7-8.5% of their 2050 stock (UBS 0.7%, Citi 2.0%, BofA 1.5-3%, MS US 2.3%, RB 5.8-8.5%).
# Early/mid/late waves are scaled so later waves start later. k and t0 are then solved exactly from
# the 2035 and 2050 anchors.
SHARE_2035_OF_2050 = {}           # ρ per scenario, solved in section 5b
# 2035 is calibrated like 2050 — ρ is solved per scenario so the Europe-32 installed base at
# end-2035 (industrial + household) equals EUROPE_SHARE_2035 x the P10/P50/P90 (same report weights and
# path splits as for 2050) of the global end-2035 installed bases in the reports. Reports that give only
# shipments are converted with one rule: geometric interpolation of annual shipments between the
# published points (2025 anchor 20,000 units, Wood Mackenzie / BofA), minus units older than the
# service life: 5 years as stated by Goldman Sachs, and an assumed 8 years for reports that state none
# (Roland Berger, Bank of America).
SHIPMENTS_2025 = 0.02e6

def installed_from_shipments(points, life, year=2035):
    """Installed base at end of `year` from annual shipments given at a few years (dict year -> units),
    geometric interpolation between points (anchored at 2025), units retired after `life` years."""
    pts = {2025: SHIPMENTS_2025, **points}
    ys = sorted(pts)
    ship = {}
    for a, b in zip(ys[:-1], ys[1:]):
        for t in range(a, b + 1):
            ship[t] = pts[a] * (pts[b] / pts[a]) ** ((t - a) / (b - a))
    return sum(v for t, v in ship.items() if year - life < t <= year)

# Roland Berger (2026) annual shipments, baseline and optimistic paths (units per year, 2030-2050)
RB_SHIP_BASE = {2030: 1e6, 2035: 10e6, 2040: 30e6, 2045: 60e6, 2050: 100e6}
RB_SHIP_OPT = {2030: 3e6, 2035: 30e6, 2040: 60e6, 2045: 120e6, 2050: 200e6}
_BOFA_SHIP = {2024: 3e3, 2025: 20e3, 2026: 90e3, 2027: 290e3, 2028: 500e3, 2029: 800e3, 2030: 1.2e6,
              2031: 1.8e6, 2032: 2.7e6, 2033: 4.5e6, 2034: 7.0e6, 2035: 10.0e6}   # BofA Exhibit 2
# Goldman Sachs: 1.4M shipments in 2035 (Du et al., Humanoid Robot: The AI accelerant, Goldman Sachs Equity
# Research, 8 January 2024).
GS_SHIP_2035 = 1.4e6
REPORTS_2035 = [
    # name, year, weight share, global installed base at end-2035, how obtained
    # 'year' is the year the forecast was first published (used for the labels and for weighting by publication
    # year). UBS is cited by its 2026 web page, which repeats the forecast of its 2025 report.
    {'name': 'Citi GPS (Dec 2024)', 'year': 2024, 'w': 1.0, 'stock': 13.3e6, 'basis': 'stated installed base'},
    {'name': 'UBS (2025)', 'year': 2025, 'w': 1.0, 'stock': 2.0e6, 'basis': 'stated (more than 2 million)'},
    {'name': 'Wood Mackenzie (2026)', 'year': 2026, 'w': 1.0, 'stock': 10.0e6, 'basis': 'stated ">10M installed"'},
    {'name': 'Goldman Sachs (2024)', 'year': 2024, 'w': 1.0,
     'stock': installed_from_shipments({2035: GS_SHIP_2035}, life=5), 'basis': '1.4M shipments in 2035, 5-yr life'},
    {'name': 'Roland Berger (2026) baseline', 'year': 2026, 'w': 0.5,
     'stock': installed_from_shipments(RB_SHIP_BASE, life=8), 'basis': '1M/10M shipments 2030/35, 8-yr life'},
    {'name': 'Roland Berger (2026) optimistic', 'year': 2026, 'w': 0.5,
     'stock': installed_from_shipments(RB_SHIP_OPT, life=8), 'basis': '3M/30M shipments 2030/35, 8-yr life'},
    {'name': 'BofA (Mar 2026)', 'year': 2026, 'w': 1.0,
     'stock': sum(v for t, v in _BOFA_SHIP.items() if t > 2035 - 8), 'basis': 'Exhibit 2 shipments, 8-yr life*'},
]
# *BofA Exhibit 3 shows ~67M units in operation in 2035, more than BofA's own cumulative shipments
#  (28.9M, Exhibit 2); the shipment-consistent value is used.
EUROPE_SHARE_2035 = 0.10          # China holds ~90% of today's deployments
WAVE_2035_SCALE = {'early': 1.5, 'mid': 0.6, 'late': 0.25}
RES_SAT_MULT = {'Low': 3.0, 'Medium': 2.2, 'High': 1.6}   # saturation = target x mult (max 0.95)

# ------------------------------------------------------------------------------------
# MARKET REPORTS -> Europe-32 2050 equivalents (scenario calibration)
#   Equal weights (RECENCY_WEIGHTING = False). Each report enters with its latest edition, so upward revisions
#   are already included; weighting by publication year is a sensitivity input. Reports with two
#   paths (Roland Berger baseline/optimistic; BofA exponential/S-curve reading) split their weight.
#   Industrial units are read as worker-equivalents (all reports assume 1 robot : 1 worker).
#   EUROPE_SHARE_IND (0.12): MS puts the US at 7.7% of the 2050 fleet (77.7M of 1,010M);
#   scaled by employment (241M jobs in Europe-32 vs 152M in the US) this gives ~12%. Europe's share of
#   new industrial robot installations was 16% in 2024 (EU 12.5%), of the operational stock ~17%.
#   EUROPE_SHARE_HH (0.167): household robots concentrated in high-income countries and
#   China: 80% (70-90%) of global household robots in a group holding 1.13bn of
#   ~2.51bn households in 2050 (BofA Exhibit 3 basis), i.e. 0.47 robots per household there in BofA.
#   Europe-32 households are held at today's Eurostat count (lfst_hhnhtych; Serbia, Bosnia and
#   Herzegovina, North Macedonia and Montenegro in the rest-of-world group): 0.8 x 234.9/1130
#   + 0.2 x 4.7/1380 = 16.7%.
# ------------------------------------------------------------------------------------
EUROPE_SHARE_IND = 0.12
EUROPE_SHARE_HH = 0.167
REPORTS = [
    # name, year first published (see REPORTS_2035), weight share, global 2050 stock, household share of stock
    # Citi is translated like the other reports (global fleet x Europe's shares). Its regional rates
    # (22% / 11% / 5% of households, 30% / 20% / 10% of industrial workers) imply 400M household and 248M
    # other humanoids in 2050; applying them directly would keep Citi's own regional split, in which China
    # adopts at half the developed-region rate.
    {'name': 'Citi GPS (Dec 2024)',               'year': 2024, 'w': 1.0, 'stock': 648e6, 'hh_share': 400 / 648},
    {'name': 'Morgan Stanley (Apr 2025)',         'year': 2025, 'w': 1.0, 'stock': 1.01e9, 'hh_share': 80 / 1010},
    {'name': 'UBS (2025)',                        'year': 2025, 'w': 1.0, 'stock': 300e6, 'hh_share': 0.40},  # split assumed
    # Roland Berger: installed base at end-2050 from its shipment paths, same geometric interpolation and
    # assumed 8-yr service life (Roland Berger states none), as for 2035 (570M / 1,139M; linear interpolation
    # would give 582M / 1,164M)
    {'name': 'Roland Berger (2026) baseline',     'year': 2026, 'w': 0.5,
     'stock': installed_from_shipments(RB_SHIP_BASE, life=8, year=2050), 'hh_share': 0.40},  # split assumed
    {'name': 'Roland Berger (2026) optimistic',   'year': 2026, 'w': 0.5,
     'stock': installed_from_shipments(RB_SHIP_OPT, life=8, year=2050), 'hh_share': 0.40},
    # BofA Exhibit 3 (units in operation, read from the PDF's vector chart): 2050 = 76M industrial +
    # 506M service + 668M household = 1,250M; 2040 = 279M ("~300M"), 2060 = 3,013M ("3bn")
    {'name': 'BofA (Mar 2026)',                   'year': 2026, 'w': 1.0, 'stock': 1.25e9, 'hh_share': 668 / 1250},
]
SCENARIO_QUANTILES = {'Low': 0.10, 'Medium': 0.50, 'High': 0.90}

scenarios = {
    'Low': {'color': '#2ca02c'},
    'Medium':     {'color': '#1f77b4'},
    'High':      {'color': '#d62728'},
}
# Demographic gap: fall in labour supply vs 2025, reached linearly by 2050. EC 2024 Ageing Report
# (Institutional Paper 279), Table II.1.26: EU labour force aged 20-64 falls from 209.2M (2025) to 193.6M
# (2050), i.e. -7.5% (and -12% from 2022 to 2070). Used only for the gap-filling vs displacement split.
LABOUR_GAP_2050 = 0.075


# MS occupational optionality mapped to ISCO-08 major groups, for ISCO_NACE_FILE
ISCO_OPTIONALITY = {
    'OC1': 0.12,  # Managers                           (MS Management 12%)
    'OC2': 0.20,  # Professionals   (health 41%, teaching/engineering 33%, business 6%, ICT 0%)
    'OC3': 0.25,  # Technicians and associate professionals
    'OC4': 0.24,  # Clerical support                   (MS Office & admin 24%)
    'OC5': 0.55,  # Service and sales  (food prep 64%, personal care 61%, protective 58%, sales 43%)
    'OC6': 0.67,  # Skilled agricultural               (MS Farming 67%)
    'OC7': 0.68,  # Craft and related trades           (construction 70%, maintenance 66%)
    'OC8': 0.55,  # Plant/machine operators, assemblers (production 68%, transport 55%)
    'OC9': 0.68,  # Elementary occupations             (cleaning 67%, labourers ~70%)
    'OC0': 0.30,  # Armed forces
}
ISCO_LABEL_TO_CODE = {'Managers': 'OC1', 'Professionals': 'OC2', 'Technicians': 'OC3', 'Clerical': 'OC4',
                      'Service and sales': 'OC5', 'Skilled agricultural': 'OC6', 'Craft': 'OC7',
                      'Plant and machine': 'OC8', 'Elementary': 'OC9', 'Armed forces': 'OC0'}
# Sector-specific overrides where an ISCO major group mixes very different MS occupation groups
ISCO_OPTIONALITY_OVERRIDES = {
    ('Human health and social work activities', 'OC2'): 0.41,   # MS Healthcare practitioners 41%
    ('Human health and social work activities', 'OC3'): 0.41,   # associate health professionals
    ('Human health and social work activities', 'OC5'): 0.66,   # care workers = MS Healthcare support 66%
    ('Education', 'OC2'): 0.33,                                 # MS Educational instruction 33%
    ('Information and communication', 'OC2'): 0.00,             # MS Computer & mathematical 0%
    ('Financial and insurance activities', 'OC2'): 0.06,        # MS Business & financial operations 6%
    ('Financial and insurance activities', 'OC3'): 0.06,
    ('Professional, scientific and technical activities', 'OC2'): 0.10,  # legal 2%, engineering 33%, business 6%
    ('Transportation and storage', 'OC8'): 0.35,                # drivers: MS scores truck drivers 30%
    ('Accommodation and food service activities', 'OC5'): 0.64, # MS Food preparation & serving 64%
}
if _S['ISCO_OPTIONALITY'] is not None:
    ISCO_OPTIONALITY = _S['ISCO_OPTIONALITY']
if _S['ISCO_OPTIONALITY_OVERRIDES'] is not None:
    ISCO_OPTIONALITY_OVERRIDES = _S['ISCO_OPTIONALITY_OVERRIDES']

# %%
# =====================================================================================
# 3. EXTERNAL BENCHMARKS (comparison loads)
# =====================================================================================
# DATA CENTRES: IEA Key Questions on Energy and AI (2026), Table A.4, data-centre electricity consumption,
# region 'Europe', Base Case (the table has no EU row; the IEA's Europe also includes the United Kingdom, Norway,
# Switzerland, Türkiye, Ukraine, Israel and the Western Balkans, Annex B). The European Commission (COM(2026) 500)
# quotes these Europe values as EU consumption. The 2025 value is the starting point for data-centre growth in
# Fig. 3b/3c, used for the EU-27. The IEA projects no further than 2035, so the 2050 data-centre benchmark is the
# TYNDP 2026 (TYNDP26['dc_2050'] below; Fig. 3b reads it from the ETM dashboard).
IEA_DC_EUROPE = {2023: 66, 2024: 68, 2025: 72, 2030: 114}
# Comparisons are shown as growth from 2025, the first year of humanoid deployment.
BASE_YEAR = 2025

# OTHER NEW LOADS: growth in final electricity demand 2023-2050 in the central scenario (NT+) of
# ENTSO-E/ENTSOG TYNDP 2026 Draft Scenarios Report (July 2026), EU27. Sector values read from the vector
# data of Figure 23 (+/-2%): transport 77 -> 1,016 TWh, industry 844 -> 1,310, built environment (incl. data
# centres, net of efficiency) 1,405 -> 1,828; passenger EVs 570 TWh in 2050 (text, Figure 35); total final
# electricity demand 2,380 -> 4,220 TWh; peak demand 851 GW in 2050. TYNDP 2026 gives one scenario for 2050
# (economic variants stop at 2040), so these benchmarks carry no range. They cover the EU27 only: compare with
# the EU27 subset of humanoid demand (printed below). Replaces Eurelectric Decarbonisation Speedways (2023).
TYNDP26 = {'final_2023': 2380, 'final_2050': 4220, 'transport_growth': 939, 'pev_2050': 570,
           'industry_growth': 466, 'buildings_growth': 423, 'peak_2050_GW': 851}
# Growth from 2025. TYNDP 2026 gives no 2025 values: 2025 is interpolated at a constant growth rate between
# the report's 2023 values (above) and the 2030 values of the ETM dashboard (data/tyndp, NT, EU27 final electricity:
# transport 291, industry 1,025, households + buildings 1,551, total 2,922 TWh). Passenger EVs used about 25 TWh in
# 2025 (EVs reached about 1% of European electricity demand in 2024; IEA Global EV Outlook 2025).
_TY23 = {'transport': 77, 'industry': 844, 'buildings': 1405, 'final': 2380}
_TY30 = {'transport': 291, 'industry': 1025, 'buildings': 1551, 'final': 2922}
_TY50 = {'transport': 1016, 'industry': 1310, 'buildings': 1828, 'final': 4220}
for _k in _TY23:
    TYNDP26[f'{_k}_2025'] = _TY23[_k] * (_TY30[_k] / _TY23[_k]) ** ((BASE_YEAR - 2023) / 7)
    TYNDP26[f'{_k}_growth_2025'] = _TY50[_k] - TYNDP26[f'{_k}_2025']
TYNDP26['pev_2025'] = 25
TYNDP26['pev_growth_2025'] = TYNDP26['pev_2050'] - TYNDP26['pev_2025']
# Data centres, TYNDP 2026 ETM dashboard, sub-sector 'Datacenters & ICT' (EU27, National Trends, final
# electricity): 219.5 TWh in 2030, 451.3 TWh in 2050. The dashboard starts in 2030, so growth is counted from the
# IEA's 2025 value for Europe (72 TWh). Fig. 3b recomputes this from data/tyndp.
TYNDP26['dc_2050'] = 451.3
TYNDP26['dc_growth_2025'] = TYNDP26['dc_2050'] - IEA_DC_EUROPE[BASE_YEAR]
# Current electricity demand, TWh (2024): Eurostat nrg_cb_e, 'Available for final consumption' (final
# consumption plus statistical differences; excludes network losses and energy-sector own use), extracted
# 05/10/2026 (last update 11/09/2026). United Kingdom: DESNZ, DUKES 2025, Chapter 5 (final consumption 2024).
# Same final-demand basis as the TYNDP 2026 comparison values.
ELECTRICITY_YEAR = 2024
electricity_twh_dict = {
    'Austria': 65.39, 'Belgium': 79.73, 'Bulgaria': 32.20, 'Croatia': 17.13, 'Cyprus': 5.27,
    'Czechia': 57.08, 'Denmark': 33.70, 'Estonia': 7.03, 'Finland': 76.68, 'France': 410.66,
    'Germany': 475.39, 'Greece': 50.86, 'Hungary': 43.35, 'Ireland': 32.67, 'Italy': 292.64,
    'Latvia': 6.75, 'Lithuania': 11.61, 'Luxembourg': 6.20, 'Malta': 2.88, 'Netherlands': 109.59,
    'Poland': 153.84, 'Portugal': 51.36, 'Romania': 46.48, 'Slovakia': 22.12, 'Slovenia': 12.45,
    'Spain': 236.57, 'Sweden': 124.68, 'Norway': 128.73, 'Serbia': 30.87,
    'Bosnia and Herzegovina': 11.13, 'North Macedonia': 5.70, 'United Kingdom': 272.40,
}
EU27 = [c for c in electricity_twh_dict if c not in ('United Kingdom', 'Norway', 'Serbia', 'Bosnia and Herzegovina', 'North Macedonia')]

# %%
# =====================================================================================
# 4. LOAD & CLEAN DATA
# =====================================================================================
df_hh = pd.read_csv(HOUSEHOLD_FILE)
df_total_hh = df_hh[(df_hh['phhcomp'] == 'Total') & (df_hh['n_child'] == 'Total') & (df_hh['agechild'] == 'Total')]
latest_per_geo = df_total_hh.sort_values('TIME_PERIOD').groupby('geo').last().reset_index()
exclude_geos = ['Euro area – 21 countries (from 2026)', 'European Union - 27 countries (from 2020)', 'Türkiye']
latest_per_geo = latest_per_geo[~latest_per_geo['geo'].isin(exclude_geos)].copy()
latest_per_geo['households'] = latest_per_geo['OBS_VALUE'] * 1000
latest_per_geo['current_electricity_twh'] = latest_per_geo['geo'].map(electricity_twh_dict)

# Household time use: hours per person per day on each task (Eurostat HETUS, OECD Time Use Database converted to
# the HETUS categories, or nearby countries; adult care estimated), from src/build_household_time_use.py
_tu = pd.read_csv(TIME_USE_FILE)
_pp = {r['country']: {k: float(r[k]) for k in HH_TASKS} for _, r in _tu.iterrows()}
_hc = df_hh[(df_hh['n_child'] == 'Total') & (df_hh['agechild'] == 'Total')]
_hc = _hc.sort_values('TIME_PERIOD').groupby(['geo', 'phhcomp'])['OBS_VALUE'].last().unstack()
_other = _hc['Total'] - _hc['One adult'] - _hc['Couple']
ADULTS_PER_HH = ((_hc['One adult'] + 2 * _hc['Couple'] + OTHER_HH_ADULTS * _other) / _hc['Total']).to_dict()
HH_TASK_HOURS = {g: {k: v * ADULTS_PER_HH[g] for k, v in _pp[g].items()}   # country -> {task: h per household per day}
                 for g in latest_per_geo['geo'] if g in _pp and g in ADULTS_PER_HH}


def hh_share_path(P):
    """Share of household task time robots can take over, by task, as arrays over `years`."""
    end = HH_SHARES[P['hh_share_2050']]
    anchors = {2026: HH_SHARES['delphi_5y'], 2031: HH_SHARES['delphi_10y'], 2050: end}
    ys = sorted(anchors)
    return {k: np.interp(years, ys, [anchors[y][k] for y in ys]) for k in HH_TASKS}


def hh_active_hours(country, P, shares=None):
    """Robot active hours per household per day, array over `years`."""
    shares = shares or hh_share_path(P)
    work = sum(HH_TASK_HOURS[country][k] * shares[k] * (1 + P.get('hh_rebound', 0.0) * (k == 'cleaning'))
               for k in HH_TASKS)
    return work / P['theta_home'] + HH_EXTRA_ACTIVE_H


_w = latest_per_geo.set_index('geo')['households']
_sh = hh_share_path(BASE_PARAMS)
_i50, _i35 = int(np.where(years == 2050)[0][0]), int(np.where(years == 2035)[0][0])
_geos = list(HH_TASK_HOURS)
_wsum = sum(_w[g] for g in _geos)
_h = {g: hh_active_hours(g, BASE_PARAMS, _sh) for g in _geos}
_tot = sum(sum(HH_TASK_HOURS[g].values()) * _w[g] for g in _geos) / _wsum
print(f"Household work ({TIME_USE_FILE}): {len(_geos)} countries, {_tot:.2f} h housework & care per household per day")
for _yy, _ii in ((2035, _i35), (2050, _i50)):
    _share = sum(sum(HH_TASK_HOURS[g][k] * _sh[k][_ii] for k in HH_TASKS) * _w[g] for g in _geos) / _wsum / _tot
    _mean = sum(_h[g][_ii] * _w[g] for g in _geos) / _wsum
    print(f"  {_yy}: robots take over {100*_share:.0f}% -> active {_mean:.2f} h/day "
          f"({min(v[_ii] for v in _h.values()):.1f}-{max(v[_ii] for v in _h.values()):.1f} by country)")
for _name in ('delphi_10y', 'hertog_fo', 'hertog_nri', 'hertog_ons'):
    _s = HH_SHARES[_name]
    _share = sum(sum(HH_TASK_HOURS[g][k] * _s[k] for k in HH_TASKS) * _w[g] for g in _geos) / _wsum / _tot
    print(f"  2050 with '{_name}' shares: {100*_share:.0f}% -> {_share*_tot/ROBOT_PRODUCTIVITY + HH_EXTRA_ACTIVE_H:.2f} h/day")


def _taken_over_pct(shares):
    """Share of household task time that robots take over (%), weighted by task time and households."""
    return 100 * sum(sum(HH_TASK_HOURS[g][k] * shares[k] for k in HH_TASKS) * _w[g] for g in _geos) / _wsum / _tot


_iy = {y: int(np.where(years == y)[0][0]) for y in (2026, 2031, 2035, 2050)}
# Household time use and robot working hours as quoted in the text (household-weighted means over the 32 countries)
HH_TIME_SUMMARY = {
    'housework_h_per_household_day': _tot,
    'housework_h_per_person_day': sum(sum(HH_TASK_HOURS[g].values()) / ADULTS_PER_HH[g] * _w[g] for g in _geos) / _wsum,
    'adults_per_household': sum(ADULTS_PER_HH[g] * _w[g] for g in _geos) / _wsum,
    'taken_over_pct': {str(y): _taken_over_pct({k: _sh[k][i] for k in HH_TASKS}) for y, i in _iy.items()},
    'taken_over_pct_2050_range': [_taken_over_pct(HH_SHARES['delphi_10y']), _taken_over_pct(HH_SHARES['hertog_fo'])],
    'active_h_per_day': {str(y): sum(_h[g][_iy[y]] * _w[g] for g in _geos) / _wsum for y in (2035, 2050)},
    'active_h_per_day_2050_range': [min(v[_i50] for v in _h.values()), max(v[_i50] for v in _h.values())],
}
TORNADO_RANGES['hh_share_2050'] = ('delphi_10y', 'hertog_fo', 'Household work robots take over, 2050 ({:.0f}% / {:.0f}%)'
                                   .format(*HH_TIME_SUMMARY['taken_over_pct_2050_range']))

df_labor = pd.read_csv(LABOUR_FILE)
df_labor['Economic Sector (NACE Rev. 2)'] = df_labor['Economic Sector (NACE Rev. 2)'].astype(str).str.strip()
df_labor['Country'] = df_labor['Country'].astype(str).str.strip()
df_merged = df_labor
valid_countries = [c for c in latest_per_geo['geo'].dropna() if c in df_labor['Country'].values]
latest_per_geo = latest_per_geo[latest_per_geo['geo'].isin(valid_countries)].copy()
df_merged_valid = df_merged[df_merged['Country'].isin(valid_countries)].copy()

# Employment cells that Eurostat does not publish (small or confidential, mostly mining, utilities and extraterritorial
# organisations) count as no employment, so no robots: list them in the log
_no_emp = df_merged_valid[df_merged_valid['Economic Sector (NACE Rev. 2)'].isin(SECTOR_PARAMS)
                          & df_merged_valid['Employed Persons'].isna()]
if len(_no_emp):
    print(f"Employment not published (counted as zero) in {len(_no_emp)} country-sector cells: "
          + "; ".join(f"{c} ({s})" for c, s in zip(_no_emp['Country'], _no_emp['Economic Sector (NACE Rev. 2)'])))

# Fill the few missing weekly-hours cells (Luxembourg, Slovenia) with the sector's EU mean
sector_mean_hours = df_merged_valid.groupby('Economic Sector (NACE Rev. 2)')['Avg Weekly Hours'].transform('mean')
bad = df_merged_valid['Avg Weekly Hours'].isna() | (df_merged_valid['Avg Weekly Hours'] <= 0)
df_merged_valid.loc[bad, 'Avg Weekly Hours'] = sector_mean_hours[bad]

# Humanoidable shares from Eurostat lfsa_eisn2 (SDMX-CSV with labels, like estat_household.csv).
# Uses each country's latest available year (UK: 2019), MS optionality by ISCO major group with the
# sector-specific overrides above, and falls back to the Europe-32 pooled value where confidential
# ('u'-flagged) cells leave less than MIN_ISCO_COVERAGE of a country-sector's employment observed.
H_BY_COUNTRY = {}          # (country, sector) -> H_s; missing: the pooled value in SECTOR_PARAMS
MIN_ISCO_COVERAGE = 0.7
iso = pd.read_csv(ISCO_NACE_FILE)
iso = iso[iso['geo'].isin(valid_countries)].copy()
def _group(label):
    for k, v in ISCO_LABEL_TO_CODE.items():
        if str(label).startswith(k):
            return v
    return None
latest_year = iso.dropna(subset=['OBS_VALUE']).groupby('geo')['TIME_PERIOD'].max()
iso = iso[iso['TIME_PERIOD'] == iso['geo'].map(latest_year)]
sector_total = (iso[iso['isco08'] == 'Total'].set_index(['geo', 'nace_r2'])['OBS_VALUE'])
occ = iso[iso['isco08'].map(_group).notna()].dropna(subset=['OBS_VALUE']).copy()
occ['isco'] = occ['isco08'].map(_group)
occ['opt'] = [ISCO_OPTIONALITY_OVERRIDES.get((n, c), ISCO_OPTIONALITY[c]) for n, c in zip(occ['nace_r2'], occ['isco'])]
occ['w'] = occ['OBS_VALUE'] * occ['opt']
pooled = occ.groupby('nace_r2')['w'].sum() / occ.groupby('nace_r2')['OBS_VALUE'].sum()
by_cs = occ.groupby(['geo', 'nace_r2']).agg(w=('w', 'sum'), e=('OBS_VALUE', 'sum'))
n_country, n_fallback = 0, 0
for (geo, sector), r in by_cs.iterrows():
    if sector not in SECTOR_PARAMS:
        continue
    cover = r['e'] / sector_total.get((geo, sector), np.nan)
    if r['e'] > 0 and cover >= MIN_ISCO_COVERAGE:
        H_BY_COUNTRY[(geo, sector)] = float(r['w'] / r['e']); n_country += 1
    else:
        n_fallback += 1
for sector, h_new in pooled.items():
    if sector in SECTOR_PARAMS:
        p_ = SECTOR_PARAMS[sector]
        SECTOR_PARAMS[sector] = (p_[0], round(float(h_new), 3), p_[2])
_missing = [x for x, p_ in SECTOR_PARAMS.items() if p_[1] is None]
if _missing:
    raise ValueError(f"No lfsa_eisn2 data for: {_missing}")
print(f"H_s from {ISCO_NACE_FILE}: {n_country} country-sector values, {n_fallback} fall back to the pooled value "
      f"(years used: {dict(latest_year[latest_year < latest_year.max()])} else {latest_year.max()})")
print("Pooled Europe-32 humanoidable shares:")
for sector, p_ in SECTOR_PARAMS.items():
    print(f"  {p_[1]:.2f}  {sector}")

# WEEKEND WORK: share of each country-sector's humanoidable work done by people who usually work at weekends,
# from Eurostat lfsa_qoe_3b3 (employed persons 15-64, by ISCO-08 major group; each country's latest year, EU-27 value
# where a cell is missing) weighted by the humanoidable employment of each occupation group in the sector (lfsa_eisn2
# x MS optionality, as for H_s). Used only for working-day and weekend charging profiles (the evening peak falls on a
# working day); annual energy does not depend on it.
def _read_weekend(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True)
    summ = [r for r in wb['Summary'].iter_rows(values_only=True) if r and r[1] and str(r[1]).startswith('Sheet')]
    out = {}
    for r in summ:
        if r[6] != 'Employed persons':
            continue
        code = 'TOTAL' if r[7] == 'Total' else _group(r[7])
        if code is None:
            continue
        rows = list(wb[r[1]].iter_rows(values_only=True))
        hdr = next(x for x in rows if x and x[0] == 'TIME')
        yrs = [(j, int(v)) for j, v in enumerate(hdr) if j and v not in (None, '') and str(v).isdigit()]
        for x in rows:
            if x and isinstance(x[0], str):
                vals = [(y, x[j]) for j, y in yrs if isinstance(x[j], (int, float))]
                if vals:
                    out[(x[0], code)] = max(vals)[1] / 100
    return out
_wk = _read_weekend(WEEKEND_FILE)
_eu = 'European Union - 27 countries (from 2020)'
occ['wk'] = [_wk.get((g, c), _wk.get((_eu, c), _wk[(_eu, 'TOTAL')])) for g, c in zip(occ['geo'], occ['isco'])]
_a = occ.assign(x=occ['w'] * occ['wk']).groupby(['geo', 'nace_r2'])[['x', 'w']].sum()
WEEKEND_SHARE = {k: float(v['x'] / v['w']) for k, v in _a.iterrows() if v['w'] > 0}   # (country, sector) -> share
_pool = occ.assign(x=occ['w'] * occ['wk']).groupby('nace_r2')[['x', 'w']].sum()
WEEKEND_SHARE_POOLED = {k: float(v['x'] / v['w']) for k, v in _pool.iterrows()}
print("Weekend work, share of humanoidable work (Europe-32 pooled):")
for sector in SECTOR_PARAMS:
    print(f"  {100 * WEEKEND_SHARE_POOLED.get(sector, float('nan')):5.1f}%  {sector}")
def weekend_share(country, sector):
    return WEEKEND_SHARE.get((country, sector), WEEKEND_SHARE_POOLED.get(sector, 0.22))
def working_day_factor(w, day='working'):
    """Multiplier on average-day work: non-weekend workers work Monday-Friday, weekend workers spread their hours
    over the week. Working day 7/5 (1 - w) + w; weekend day w; five working and two weekend days average to 1."""
    return 1.4 - 0.4 * w if day == 'working' else w

modelled = set(SECTOR_PARAMS)
ignored = df_merged_valid.loc[(~df_merged_valid['Economic Sector (NACE Rev. 2)'].isin(modelled)) &
                              (df_merged_valid['Employed Persons'] > 0), 'Economic Sector (NACE Rev. 2)'].unique()
print("Countries:", len(valid_countries), "| employment:",
      f"{df_merged_valid['Employed Persons'].sum()/1e6:.1f}M", "| households:",
      f"{latest_per_geo['households'].sum()/1e6:.1f}M")
print("Sectors with employment not modelled as industrial substitution:", list(ignored))

total_households = latest_per_geo['households'].sum()
total_baseline_twh = latest_per_geo['current_electricity_twh'].sum()

# %%
# =====================================================================================
# 4b. SCENARIO CALIBRATION FROM MARKET REPORTS (weighted quantiles; equal weights)
# =====================================================================================
def weighted_quantile(values, weights, q):
    v, w = np.asarray(values, float), np.asarray(weights, float)
    o = np.argsort(v); v, w = v[o], w[o]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, cw, v))

def _H(country, sector):
    return H_BY_COUNTRY.get((country, sector), SECTOR_PARAMS[sector][1])

emp_rows = df_merged_valid[df_merged_valid['Economic Sector (NACE Rev. 2)'].isin(SECTOR_PARAMS)]
emp_total_modelled = np.nan_to_num(emp_rows['Employed Persons']).sum()

report_rows = []
for r in REPORTS:
    weight = (RECENCY_BASE ** (r['year'] - 2024) if RECENCY_WEIGHTING else 1.0) * r['w']
    ind_eu = r['stock'] * (1 - r['hh_share']) * EUROPE_SHARE_IND
    hh_eu = r['stock'] * r['hh_share'] * EUROPE_SHARE_HH
    report_rows.append({'report': r['name'], 'weight': weight, 'ind_worker_eq_M': ind_eu / 1e6,
                        'ind_share_of_employment': ind_eu / emp_total_modelled,
                        'hh_units_M': hh_eu / 1e6, 'hh_share_of_households': hh_eu / total_households})
report_table = pd.DataFrame(report_rows)

TARGETS = {}
for sc, qv in SCENARIO_QUANTILES.items():
    TARGETS[sc] = {'ind_share': weighted_quantile(report_table['ind_share_of_employment'], report_table['weight'], qv),
                   'hh_share': weighted_quantile(report_table['hh_share_of_households'], report_table['weight'], qv)}

# Solve a multiplier m per scenario so that 2050 worker-equivalents hit the target:
#   realisation(wave) = min(m * WAVE_SHAPE[wave], 0.97 * LONG_RUN_CEILING[sc])
def _worker_eq_share(m, sc):
    tot = 0.0
    for _, row in emp_rows.iterrows():
        sector = row['Economic Sector (NACE Rev. 2)']
        real = min(m * WAVE_SHAPE[SECTOR_PARAMS[sector][0]], 0.97 * LONG_RUN_CEILING[sc])
        tot += np.nan_to_num(row['Employed Persons']) * _H(row['Country'], sector) * real
    return tot / emp_total_modelled

REALISATION_2050, RES_SCENARIOS = {}, {}
for sc in scenarios:
    target = TARGETS[sc]['ind_share']
    feasible = _worker_eq_share(10.0, sc)
    if target >= feasible:
        m = 10.0
        print(f"  {sc}: report target {100*target:.1f}% of employment exceeds the humanoidable pool "
              f"available by 2050 ({100*feasible:.1f}%) -> capped")
    else:
        lo, hi = 0.0, 10.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if _worker_eq_share(mid, sc) < target else (lo, mid)
        m = 0.5 * (lo + hi)
    REALISATION_2050[sc] = {w: min(m * f, 0.97 * LONG_RUN_CEILING[sc]) for w, f in WAVE_SHAPE.items()}
    t_hh = TARGETS[sc]['hh_share']
    RES_SCENARIOS[sc] = {'target_2050': t_hh, 'L': min(0.95, max(t_hh * RES_SAT_MULT[sc], t_hh / 0.9))}

_wlabel = (f"weight = {RECENCY_BASE:g}^(year-2024) x path share" if RECENCY_WEIGHTING
           else "equal weights; reports with two paths split their weight")
print(f"\nMARKET-REPORT CALIBRATION (Europe-32, 2050; {_wlabel})")
print(report_table.assign(ind_share_of_employment=lambda d: (100 * d.ind_share_of_employment).round(1),
                          hh_share_of_households=lambda d: (100 * d.hh_share_of_households).round(1))
      .round(1).to_string(index=False))
for sc in scenarios:
    rr = REALISATION_2050[sc]
    print(f"  {sc:12s} P{int(100*SCENARIO_QUANTILES[sc]):02d}: industry {100*TARGETS[sc]['ind_share']:.1f}% of employment "
          f"(realisation of H: early {rr['early']:.2f}, mid {rr['mid']:.2f}, late {rr['late']:.2f}) | "
          f"households {100*RES_SCENARIOS[sc]['target_2050']:.1f}% (saturation {100*RES_SCENARIOS[sc]['L']:.0f}%)")

# %%
# =====================================================================================
# 5. MODEL FUNCTIONS
# =====================================================================================
def anchored_logistic(t, L, target_2035, target_2050, base_year=2025):
    """Logistic with ceiling L passing through target_2035 and target_2050 (k and t0 solved exactly),
    shifted to zero in base_year and rescaled so the 2050 value is exact. DIFFUSION_CURVE selects a variant:
    'gompertz' (same anchors and ceiling) or 'bass' (ceiling L as market potential, p fitted to target_2035 with
    q = BASS_Q, so 2050 follows from the curve)."""
    if L <= 0 or target_2050 <= 0:
        return np.zeros_like(t, dtype=float)
    if DIFFUSION_CURVE == 'gompertz':
        return anchored_gompertz(t, L, target_2035, target_2050, base_year)
    if DIFFUSION_CURVE == 'bass':
        return bass_from_2035(t, L, target_2035, BASS_Q, base_year)
    target_2050 = min(target_2050, 0.97 * L)
    target_2035 = min(max(target_2035, 1e-6), 0.9 * target_2050)
    a35, a50 = np.log(L / target_2035 - 1), np.log(L / target_2050 - 1)
    k = (a35 - a50) / 15.0
    t0 = 2050 + a50 / k
    f = lambda x: L / (1 + np.exp(-k * (x - t0)))
    return np.maximum(f(t) - f(base_year), 0) * target_2050 / (f(2050) - f(base_year))


def anchored_gompertz(t, L, target_2035, target_2050, base_year=2025):
    """Gompertz L*exp(-b*exp(-c*(t-2050))) through target_2035 and target_2050, shifted and rescaled as the logistic."""
    target_2050 = min(target_2050, 0.97 * L)
    target_2035 = min(max(target_2035, 1e-6), 0.9 * target_2050)
    l35, l50 = np.log(np.log(L / target_2035)), np.log(np.log(L / target_2050))
    c = (l35 - l50) / 15.0
    b = np.log(L / target_2050)
    f = lambda x: L * np.exp(-b * np.exp(-c * (x - 2050)))
    return np.maximum(f(t) - f(base_year), 0) * target_2050 / (f(2050) - f(base_year))


def bass_from_2035(t, L, target_2035, q, base_year=2025):
    """Bass cumulative adoption with market potential L, imitation q and innovation p fitted so that the curve
    reaches target_2035 in 2035 (zero in base_year)."""
    F = lambda x, p: L * (1 - np.exp(-(p + q) * x)) / (1 + q / p * np.exp(-(p + q) * x))
    tau = np.maximum(np.asarray(t, float) - base_year, 0)
    target_2035 = min(max(target_2035, 1e-9), 0.99 * L)
    lo, hi = 1e-12, 1.0
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if F(2035 - base_year, mid) < target_2035 else (lo, mid)
    return F(tau, np.sqrt(lo * hi))


def feasible_active_hours(active_kw, nonactive_kw, charge_eff, charger_kw, wait_share=0.0):
    """Max daily working hours a such that the time away from the charger, working and waiting (a (1 + wait_share)),
    plus the time to recharge the day's energy fits in 24 h: a (1 + ws) + E_day(a) / charger_kw <= 24, with
    E_day(a) = (a active_kw + (24 - a (1 + ws)) nonactive_kw) / charge_eff (grid side; active_kw per working hour,
    waiting included). Charging overlaps docked idle time. Scalars or arrays."""
    c = charge_eff * charger_kw
    return np.maximum((24 - 24 * nonactive_kw / c) / ((1 + wait_share) + (active_kw - (1 + wait_share) * nonactive_kw) / c), 0.0)


ACTIVITY = pd.read_csv(ACTIVITY_FILE, index_col=0)


def class_states(P):
    """(standing, locomotion, idle-ready) per class at the grid, with parameter overrides."""
    c = dict(POWER_CLASSES)
    st, lo, idl = c['legged_full']; c['legged_full'] = (st, P['walk_full_kw'], idl)
    st, lo, idl = c['wheeled_svc']; c['wheeled_svc'] = (st, P['drive_svc_kw'], idl)
    return c


def mix_power(x, mix, P):
    """Battery-side (work, waiting, idle-ready) kW for activity mix x and class mix `mix`.
    Work: manipulation (standing or seated) at standing power + arm + computing; locomotion at locomotion power
    + computing; load handling at locomotion power + arm + load + computing; real-world adjustment factor on measured states."""
    c = class_states(P); k = P['k_field']
    inc = {n: v * P['inc_mult'] for n, v in POWER_INCREMENTS_KW.items()}
    work = wait = idle = comp = comp_wait = 0.0
    for cl, w in mix.items():
        st, lo, idl = c[cl]
        cp = (P.get('comp_by_class') or {}).get(cl, CLASS_COMP_KW[cl] * P['comp_mult'])   # extra AI computing (kW)
        work += w * ((x['standing_manipulation'] + x['seated_manual']) * (st * k + inc['arm'])
                     + x['locomotion'] * (lo * k)
                     + x['load_handling'] * (lo * k + inc['arm'] + inc['load']))
        shares = x['standing_manipulation'] + x['seated_manual'] + x['locomotion'] + x['load_handling']
        comp += w * cp * shares        # computing is chip power drawn from the battery (no charger factor)
        wait += w * st
        comp_wait += w * cp            # perception keeps running while waiting
        idle += w * idl * P['idle_mult']
    e = CLASS_MEASURED_ETA
    return work * e + comp, wait * e + comp_wait, idle * e


def sector_power(sector, P):
    """Battery-side (work kW, waiting kW, waiting share, idle-ready kW) for a commercial sector."""
    work, wait, idle = mix_power(ACTIVITY.loc[sector], class_mix(sector, P), P)
    return work, wait, WAIT_SHARE, idle


def class_mix(sector, P):
    """CLASS_MIX[sector], with the wheeled share shifted by P['wheeled_shift'] where wheeled and legged robots mix."""
    mix = CLASS_MIX[sector]; sh = P.get('wheeled_shift', 0.0)
    wk = [k for k in mix if k.startswith('wheeled')]
    if sh == 0 or not wk or len(wk) == len(mix):
        return mix
    w = sum(mix[k] for k in wk); w2 = min(max(w + sh, 0.0), 1.0)
    return {k: mix[k] * (w2 / w if k in wk else (1 - w2) / (1 - w)) for k in mix}


def hh_power(P):
    """Battery-side (work kW, waiting kW, waiting share, idle-ready kW) of the average household robot."""
    lw = P['hh_light_share']
    mix = {'legged_full': 1 - HH_WHEELED_SHARE - lw, 'legged_light': lw, 'wheeled_svc': HH_WHEELED_SHARE}
    work, wait, idle = mix_power(ACTIVITY.loc[HH_ACTIVITY_ROW], mix, P)
    return work, wait, WAIT_SHARE, idle


def hh_active_power(P, trend=1.0):
    """Household battery-side kW per active hour for the charging profiles: work (with the power trend) plus
    waiting, net of the sleep power the waiting time would otherwise draw, so daily energy equals the annual model."""
    work, wait, ws, _ = hh_power(P)
    return work * trend + ws * (wait - hh_nonwork(P, 0.0)[3])


def ready_power(p_damp, P):
    """Battery-side kW when ready: today's idle/damping mode, or an optimised standby for a share std_opt."""
    return (1 - P['std_opt']) * p_damp + P['std_opt'] * P['ready_opt_kw']


def hh_nonwork(P, a):
    """Household robot outside work for active hours a (h/day, scalar or array): (ready hours incl. idle-ready,
    their mean battery-side kW, off hours, battery-side kW when off incl. households that keep it ready)."""
    _, _, ws, hidle = hh_power(P)
    p_ready = ready_power(hidle, P)
    p_off = P['hh_care_ready'] * p_ready + (1 - P['hh_care_ready']) * P['off_kw']
    free = np.clip(24 - a * (1 + ws) - P['res_idle_h'], 0, None)
    off_h = np.minimum(P['hh_off_h'], free)
    ready_h = free - off_h
    idle_tot = P['res_idle_h'] + ready_h
    p_idle = (P['res_idle_h'] * hidle + ready_h * p_ready) / np.maximum(idle_tot, 1e-9)
    return idle_tot, p_idle, off_h, p_off


def nonactive_power(op, ws, pidle, P, sector=None):
    """Average battery-side kW outside working and waiting time, for `op` working hours per year."""
    non = np.maximum(8760 - op * (1 + ws), 1e-9)
    ih = np.minimum(P['idle_work_share'] * op, non)
    r = com_ready(sector, P)             # share kept ready (care settings) or switched off outside working hours
    return (ih * pidle + (non - ih) * (r * ready_power(pidle, P) + (1 - r) * P['off_kw'])) / non


def operating_hours(sector, annual_hours, P, power=None):
    """Annual operating hours u of a commercial robot (Eq. 4): m_s x human annual hours x shift multiple, capped at
    20 h a day and at the recharge limit. `power` = sector_power(sector, P) if already known. Scalars or arrays."""
    pw, pwait, ws, pidle = power or sector_power(sector, P)
    u0 = np.minimum(SECTOR_PARAMS[sector][2] * P['shifts_mult'] * annual_hours, MAX_ROBOT_HOURS)
    a_max = 365 * feasible_active_hours(pw + ws * pwait, nonactive_power(u0, ws, pidle, P, sector), P['charge_eff'],
                                        CHARGER_KW['industrial'], ws)
    return np.minimum(u0, a_max)


def exposure(x):
    """Robot-years in each year from year-end levels: mean of start- and end-of-year values. Year-end stock x
    full-year intensity would overstate annual energy while the fleet grows."""
    return 0.5 * (x + np.concatenate([[0.0], x[:-1]]))


def run_model(overrides=None):
    """Returns results[country][scenario] with commercial and household energy (TWh), fleets and labour indicators.
    `overrides` replaces entries of BASE_PARAMS (used by the sensitivity analysis)."""
    P = {**BASE_PARAMS, **(overrides or {})}
    trend = (1 - P['eff_gain']) ** (years - 2025)            # active-power trend multiplier (work states)
    _sp = {}
    def spower(sector):                 # cached battery-side (work, waiting, waiting share, idle-ready) kW
        if sector not in _sp:
            _sp[sector] = sector_power(sector, P)
        return _sp[sector]
    hw, hwait, hws, hidle = hh_power(P)

    hh_shares = hh_share_path(P)

    def res_kwh_unit(country):          # kWh per household robot per year, array over years
        a = hh_active_hours(country, P, hh_shares)
        w = hws * a                     # waiting (standing between tasks)
        ih_, pi_, oh_, po_ = hh_nonwork(P, a)
        return (a * hw * trend + w * hwait + ih_ * pi_ + oh_ * po_) * 365 / P['charge_eff']
    gap = LABOUR_GAP_2050 * np.clip((years - 2025) / 25, 0, None)
    results = {}
    for country in valid_countries:
        df_country = df_merged_valid[df_merged_valid['Country'] == country]
        hh_count = latest_per_geo.loc[latest_per_geo['geo'] == country, 'households'].values[0]
        results[country] = {}
        for sc in scenarios:
            ind = np.zeros(len(years))
            fleet_ind = np.zeros(len(years)); worker_eq = np.zeros(len(years)); gapfill = np.zeros(len(years))
            robot_hours_ind = np.zeros(len(years))   # commercial robot operating (active) hours
            ind_ss = np.zeros(len(years)); fleet_ss = np.zeros(len(years)); ind_work = np.zeros(len(years))
            ind_wd_extra = np.zeros(len(years)); ind_we_extra = np.zeros(len(years)); fleet_by_sector = {}; twh_by_sector = {}
            ss_work = np.zeros(len(years)); ss_wd_extra = np.zeros(len(years)); ss_we_extra = np.zeros(len(years))
            employment = 0.0
            for _, row in df_country.iterrows():
                sector = row['Economic Sector (NACE Rev. 2)']
                if sector not in SECTOR_PARAMS:
                    continue
                wave, H, shifts = SECTOR_PARAMS[sector]
                H = H_BY_COUNTRY.get((country, sector), H)
                emp = np.nan_to_num(row['Employed Persons'])
                annual_hours = np.nan_to_num(row['Avg Weekly Hours']) * WEEKS_WORKED
                employment += emp

                # (1) share of employment substituted, (2) substituted human hours
                L_s, p50 = H * LONG_RUN_CEILING[sc], H * REALISATION_2050[sc][wave]
                pen = anchored_logistic(years, L_s, p50 * SHARE_2035_OF_2050[sc] * WAVE_2035_SCALE[wave], p50)
                human_hours = emp * annual_hours * pen
                # (3) robot-hours and fleet
                robot_active_hours = human_hours / P['theta']
                pw, pwait, ws, pidle = spower(sector)
                op_hours = float(operating_hours(sector, annual_hours, P, (pw, pwait, ws, pidle)))   # recharge limit does
                p_nonactive = nonactive_power(op_hours, ws, pidle, P, sector)                         # not bind centrally
                fleet = robot_active_hours / op_hours if op_hours > 0 else np.zeros(len(years))
                # (4) energy: work + waiting + idle-ready + sleep, divided by charging efficiency (robot-years basis)
                nonactive = max(8760 - op_hours * (1 + ws), 0)
                kwh = (exposure(robot_active_hours) * (pw * trend + ws * pwait) +
                       exposure(fleet) * nonactive * p_nonactive) / P['charge_eff']
                _ew = exposure(robot_active_hours) * (pw * trend + ws * pwait) / P['charge_eff'] / 1e9
                ind_work += _ew
                _wsh = weekend_share(country, sector)
                ind_wd_extra += _ew * (working_day_factor(_wsh) - 1)
                ind_we_extra += _ew * (working_day_factor(_wsh, 'weekend') - 1)
                ind += kwh / 1e9
                fleet_ind += fleet
                robot_hours_ind += robot_active_hours
                fleet_by_sector[sector] = fleet_by_sector.get(sector, 0) + fleet
                twh_by_sector[sector] = twh_by_sector.get(sector, 0) + kwh / 1e9
                # single-shift robots (for the commercial charging rules): operating hours m x human hours are read
                # as a mix of single-shift (1x) and two-shift (2x) operation, so a share 2 - m works one shift
                s_ss = float(np.clip(2 - shifts * P['shifts_mult'], 0, 1))
                if s_ss > 0 and op_hours > 0:
                    h1 = min(annual_hours, op_hours)
                    n1 = exposure(fleet * s_ss)
                    pna1 = nonactive_power(h1, ws, pidle, P, sector)
                    ind_ss += n1 * (h1 * (pw * trend + ws * pwait) + (8760 - h1 * (1 + ws)) * pna1) / P['charge_eff'] / 1e9
                    fleet_ss += fleet * s_ss
                    _sw = n1 * h1 * (pw * trend + ws * pwait) / P['charge_eff'] / 1e9      # their work energy (TWh)
                    ss_work += _sw
                    ss_wd_extra += _sw * (working_day_factor(_wsh) - 1)
                    ss_we_extra += _sw * (working_day_factor(_wsh, 'weekend') - 1)
                worker_eq += human_hours / annual_hours if annual_hours > 0 else 0
                gapfill += emp * np.minimum(pen, gap)

            r = RES_SCENARIOS[sc]
            hh_pen = anchored_logistic(years, r['L'], r['target_2050'] * SHARE_2035_OF_2050[sc], r['target_2050'])
            fleet_res = hh_count * hh_pen
            results[country][sc] = {'ind_twh': ind, 'res_twh': exposure(fleet_res) * res_kwh_unit(country) / 1e9,
                                    'fleet_ind': fleet_ind, 'fleet_res': fleet_res, 'worker_eq': worker_eq,
                                    'robot_hours_ind': robot_hours_ind,
                                    'ry_ind': exposure(fleet_ind), 'ry_res': exposure(fleet_res),
                                    'gapfill': gapfill, 'employment': employment,
                                    'ind_twh_single_shift': ind_ss, 'fleet_single_shift': fleet_ss,
                                    'ind_twh_work': ind_work, 'ind_twh_wd_extra': ind_wd_extra,
                                    'ind_twh_we_extra': ind_we_extra, 'fleet_by_sector': fleet_by_sector, 'twh_by_sector': twh_by_sector,
                                    'ind_twh_single_shift_work': ss_work, 'ind_twh_single_shift_wd_extra': ss_wd_extra,
                                    'ind_twh_single_shift_we_extra': ss_we_extra}
    return results


def eu_totals(results, i=idx_2050):
    tot = {}
    for sc in scenarios:
        tot[sc] = {k: sum(results[c][sc][k][i] for c in results)
                   for k in ('ind_twh', 'res_twh', 'fleet_ind', 'fleet_res', 'ry_ind', 'ry_res', 'worker_eq', 'gapfill')}
        tot[sc]['employment'] = sum(results[c][sc]['employment'] for c in results)
    return tot

# %%
# =====================================================================================
# 5b. 2035 CALIBRATION: solve ρ per scenario so the Europe-32 end-2035 installed base
#     (industrial + household) equals EUROPE_SHARE_2035 x GLOBAL_2035_M[scenario]
# =====================================================================================
_i35 = int(np.where(years == 2035)[0][0])
def calibration_rows(P):
    """For each employment row: robots per unit of substituted share, N h / (theta u), with its H and wave. Depends on
    theta, shifts and (through the recharge limit) the powers in P, so the global sensitivity analysis recalibrates
    the 2035 anchor with each draw's P."""
    ah = np.nan_to_num(emp_rows['Avg Weekly Hours'].to_numpy(float)) * WEEKS_WORKED
    emp = np.nan_to_num(emp_rows['Employed Persons'].to_numpy(float))
    sec = emp_rows['Economic Sector (NACE Rev. 2)'].to_numpy()
    op = np.zeros(len(ah))
    for s_ in np.unique(sec):
        m_ = sec == s_
        op[m_] = operating_hours(s_, ah[m_], P)
    f = np.divide(emp * ah, P['theta'] * op, out=np.zeros(len(ah)), where=op > 0)
    H = np.array([_H(c_, s_) for c_, s_ in zip(emp_rows['Country'], sec)])
    return f, H, np.array([SECTOR_PARAMS[s_][0] for s_ in sec])


_cal_f, _cal_H, _cal_wave = calibration_rows(BASE_PARAMS)


def europe_fleet_2035(rho, sc):
    ind = sum(f * anchored_logistic(years, H * LONG_RUN_CEILING[sc], H * REALISATION_2050[sc][w] * rho * WAVE_2035_SCALE[w],
                                    H * REALISATION_2050[sc][w])[_i35] for f, H, w in zip(_cal_f, _cal_H, _cal_wave))
    r = RES_SCENARIOS[sc]
    res = total_households * anchored_logistic(years, r['L'], r['target_2050'] * rho, r['target_2050'])[_i35]
    return ind + res

rt35 = pd.DataFrame([{'report': r['name'], 'weight': (RECENCY_BASE ** (r['year'] - 2024) if RECENCY_WEIGHTING else 1.0) * r['w'],
                      'global_installed_2035_M': r['stock'] / 1e6, 'basis': r['basis']} for r in REPORTS_2035])
GLOBAL_2035_M = {sc: weighted_quantile(rt35['global_installed_2035_M'], rt35['weight'], q)
                 for sc, q in SCENARIO_QUANTILES.items()}
print("\n2035 CALIBRATION — global end-2035 installed base in the reports (M units)")
print(rt35.round(1).to_string(index=False))
print(f"  Europe-32 target = {EUROPE_SHARE_2035:.0%} x weighted P10/P50/P90")
for sc in scenarios:
    target = EUROPE_SHARE_2035 * GLOBAL_2035_M[sc] * 1e6
    lo, hi = 1e-4, 0.3
    for _ in range(50):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if europe_fleet_2035(mid, sc) < target else (lo, mid)
    SHARE_2035_OF_2050[sc] = float(np.sqrt(lo * hi))
    print(f"  {sc:12s} global P{int(100*SCENARIO_QUANTILES[sc]):02d} {GLOBAL_2035_M[sc]:5.1f}M -> Europe {target/1e6:4.2f}M | "
          f"ρ = {100*SHARE_2035_OF_2050[sc]:.2f}% of the 2050 level")

# %%
# =====================================================================================
# 6. CENTRAL CASE
# =====================================================================================
results = run_model()
tot2050 = eu_totals(results)

# %%
# =====================================================================================
# 7. REPORT, SENSITIVITY AND OUTPUT FILES (when run as a script)
# =====================================================================================
def report():
    """Print the 2050 results, the comparison with the TYNDP 2026 and the charging feasibility."""
    print("\n" + "=" * 100)
    print("2050 RESULTS AND RECONCILIATION (Europe-32)")
    print("=" * 100)
    print(f"{'Scenario':13s}{'Ind TWh':>9s}{'Res TWh':>9s}{'Total':>8s}{'% dem':>8s}{'Ind robots':>12s}{'Res robots':>12s}"
          f"{'Worker-eq':>11s}{'% empl':>8s}{'gap-filling':>13s}{'% hh':>7s}")
    for sc, t in tot2050.items():
        total = t['ind_twh'] + t['res_twh']
        print(f"{sc:13s}{t['ind_twh']:9.0f}{t['res_twh']:9.0f}{total:8.0f}{100*total/total_baseline_twh:7.1f}%"
              f"{t['fleet_ind']/1e6:10.1f}M{t['fleet_res']/1e6:10.1f}M{t['worker_eq']/1e6:9.1f}M"
              f"{100*t['worker_eq']/t['employment']:7.1f}%{100*t['gapfill']/max(t['worker_eq'], 1):12.0f}%"
              f"{100*t['fleet_res']/total_households:6.1f}%")
    emp_total = tot2050['Medium']['employment']
    _hw = sum(np.nan_to_num(r['Employed Persons']) * _H(r['Country'], r['Economic Sector (NACE Rev. 2)'])
              for _, r in emp_rows.iterrows())
    print(f"Humanoidable share of modelled employment (long-run ceiling): {100*_hw/emp_total:.1f}%  (Morgan Stanley, US: 41%)")
    print(f"Baseline demand {total_baseline_twh:,.0f} TWh | employment {emp_total/1e6:.1f}M | households {total_households/1e6:.1f}M")
    i2035 = int(np.where(years == 2035)[0][0])
    t35 = eu_totals(results, i=i2035)
    print("\n2035 — Europe-32 year-end installed base / robot-years (M units) and energy (TWh):")
    for sc in scenarios:
        t = t35[sc]
        print(f"  {sc:12s} stock {(t['fleet_ind']+t['fleet_res'])/1e6:5.2f}M | robot-years {(t['ry_ind']+t['ry_res'])/1e6:5.2f}M | "
              f"{t['ind_twh']+t['res_twh']:5.2f} TWh (ind {t['ind_twh']:.2f}, res {t['res_twh']:.2f})")
    for yy_ in (2040, 2045):
        t_ = eu_totals(results, i=int(np.where(years == yy_)[0][0]))
        print(f"  {yy_}: " + " / ".join(f"{sc} {t_[sc]['ind_twh']+t_[sc]['res_twh']:.0f} TWh, "
                                      f"{(t_[sc]['fleet_ind']+t_[sc]['fleet_res'])/1e6:.1f}M" for sc in scenarios))
    print("  Robot-years / year-end stock, 2050: " + " / ".join(
        f"{sc} {(tot2050[sc]['ry_ind']+tot2050[sc]['ry_res'])/(tot2050[sc]['fleet_ind']+tot2050[sc]['fleet_res']):.3f}" for sc in scenarios))
    print("  Implied Europe-32 fleet growth 2035-2050 (%/yr): " + " / ".join(
        f"{sc} {100*(((tot2050[sc]['fleet_ind']+tot2050[sc]['fleet_res'])/(t35[sc]['fleet_ind']+t35[sc]['fleet_res']))**(1/15)-1):.0f}"
        for sc in scenarios))

    # COMPARISON WITH TYNDP 2026 (EU27 subset of humanoid demand)
    _h24 = np.arange(24); _shift = np.where((_h24 >= 6) & (_h24 < 22), 1.0, 0.6); _shift = _shift / _shift.sum()
    print("\nEU27 SUBSET vs TYNDP 2026 NT+ (growth in final electricity demand 2025-2050: "
          f"{TYNDP26['final_growth_2025']:,.0f} TWh; peak demand 2050: {TYNDP26['peak_2050_GW']} GW)")
    for sc in scenarios:
        ind_ = sum(results[c][sc]['ind_twh'][idx_2050] for c in EU27); res_ = sum(results[c][sc]['res_twh'][idx_2050] for c in EU27)
        pk_ind = ind_ * 1e3 / 365 * _shift[19]
        print(f"  {sc:12s} {ind_ + res_:5.0f} TWh (commercial {ind_:.0f}, household {res_:.0f}) = "
              f"{100*(ind_ + res_)/TYNDP26['final_growth_2025']:.1f}% of TYNDP growth | commercial evening-peak load "
              f"{pk_ind:.0f} GW (household charging by time of day: humanoid_figures_analysis.py)")

    # CHARGING FEASIBILITY: work + recharge within 24 h, and pack cycles per day, by sector
    print("\nCHARGING FEASIBILITY (base parameters, 2 kW industrial / 1 kW household charger, "
          f"{BATTERY_KWH} kWh pack, {USABLE_PACK_FRACTION:.0%} usable)")
    print(f"  {'Sector (shifts)':62s}{'active h/d':>11s}{'charge h/d':>11s}{'limit h/d':>10s}{'packs/d':>9s}{'h per pack':>11s}")
    _ah_mean = df_merged_valid.groupby('Economic Sector (NACE Rev. 2)')['Avg Weekly Hours'].mean() * WEEKS_WORKED
    for sector, (wave, _, shifts) in SECTOR_PARAMS.items():
        _w, _wt, _ws, _id = sector_power(sector, BASE_PARAMS)
        pw = _w + _ws * _wt                 # battery-side energy per working hour, incl. waiting
        p_na = nonactive_power(min(shifts * _ah_mean[sector], MAX_ROBOT_HOURS), _ws, _id, BASE_PARAMS, sector)
        lim = float(feasible_active_hours(pw, p_na, BASE_PARAMS['charge_eff'], CHARGER_KW['industrial'], _ws))
        a = min(shifts * _ah_mean[sector] / 365, MAX_ROBOT_HOURS / 365, lim)
        e_day = (a * pw + (24 - a * (1 + _ws)) * p_na) / BASE_PARAMS['charge_eff']
        packs = a * pw / (BATTERY_KWH * USABLE_PACK_FRACTION)
        print(f"  {(sector[:48] + f' ({shifts}x)'):62s}{a:11.1f}{e_day/CHARGER_KW['industrial']:11.1f}{lim:10.1f}{packs:9.1f}"
              f"{BATTERY_KWH*USABLE_PACK_FRACTION/pw:11.1f}")
    _ra = hh_active_power(BASE_PARAMS)
    _rh = max(hh_active_hours(g, BASE_PARAMS)[idx_2050] for g in valid_countries)     # highest-country 2050 value
    _ih, _pi, _oh, _po = hh_nonwork(BASE_PARAMS, _rh)
    _re = (_rh * _ra + _ih * _pi + (24 - _rh - _ih) * _po) / BASE_PARAMS['charge_eff']
    print(f"  {'Household robot (highest country, 2050)':62s}{_rh:11.1f}{_re/CHARGER_KW['residential']:11.1f}"
          f"{float(feasible_active_hours(_ra, 0.0, BASE_PARAMS['charge_eff'], CHARGER_KW['residential'], WAIT_SHARE)):10.1f}"
          f"{_rh*_ra/(BATTERY_KWH*USABLE_PACK_FRACTION):9.1f}{BATTERY_KWH*USABLE_PACK_FRACTION/_ra:11.1f}")
    print("  All profiles fit within 24 h; multi-shift robots need opportunity charging or pack swaps every "
          "~3-4 h of work, which is what the shift-coupled charging profile assumes.")

def sensitivity():
    """One-at-a-time sensitivity (tornado, Fig. 4): one bottom-up parameter at a time, adoption targets held fixed."""
    base_tot = {sc: tot2050[sc]['ind_twh'] + tot2050[sc]['res_twh'] for sc in scenarios}
    rows = []
    for key, (lo_v, hi_v, label) in TORNADO_RANGES.items():
        row = {'parameter': key, 'label': label, 'low_value': lo_v, 'high_value': hi_v}
        for tag, val in (('low', lo_v), ('high', hi_v)):
            t = eu_totals(run_model({key: val}))
            for sc in scenarios:
                row[f'{sc}_{tag}_TWh'] = t[sc]['ind_twh'] + t[sc]['res_twh']
        rows.append(row)
    sens = pd.DataFrame(rows)
    for sc in scenarios:
        sens[f'{sc}_swing'] = sens[f'{sc}_high_TWh'] - sens[f'{sc}_low_TWh']
    sens = sens.sort_values('Medium_swing', ascending=False)
    sens.to_csv(f"{OUT_DIR}/sensitivity_tornado_2050_TWh.csv", index=False)
    print("\nSENSITIVITY (tornado) — Europe-32 2050 TWh, low / high  [base: "
          + " / ".join(f"{sc} {base_tot[sc]:.0f}" for sc in scenarios) + "]")
    for _, r in sens.iterrows():
        print(f"  {r['label']:45s} " + " | ".join(f"{sc[:4]} {r[f'{sc}_low_TWh']:.0f}-{r[f'{sc}_high_TWh']:.0f}" for sc in scenarios))


# =====================================================================================
# 8. E2M2s INPUT FILES — annual energy, fleet, battery and charger capacity by country, plus the
#    normalised daily shape of commercial (shift-coupled) charging. Household charging shapes by country
#    and charging rule come from HETUS time-of-day data and are written by run_all.py to
#    results/model/e2m2s_household_charging_shapes.csv. Price-responsive charging is endogenous in E2M2s.
# =====================================================================================
def write_outputs():
    """Annual energy, fleets and charger capacity by country (results/model/e2m2s_*.csv)."""
    rows = []
    for c, d in results.items():
        for sc in scenarios:
            for yi, y in enumerate(years):
                if y % 5:
                    continue
                r = d[sc]
                rows.append({'country': c, 'scenario': sc, 'year': int(y),
                             'industrial_twh': r['ind_twh'][yi], 'residential_twh': r['res_twh'][yi],
                             'fleet_industrial': r['fleet_ind'][yi], 'fleet_residential': r['fleet_res'][yi],
                             'battery_gwh': (r['fleet_ind'][yi] + r['fleet_res'][yi]) * BATTERY_KWH / 1e6,
                             'charger_gw_industrial': r['fleet_ind'][yi] * CHARGER_KW['industrial'] / 1e6,
                             'charger_gw_residential': r['fleet_res'][yi] * CHARGER_KW['residential'] / 1e6})
    pd.DataFrame(rows).to_csv(f"{OUT_DIR}/e2m2s_humanoid_demand.csv", index=False)
    h = np.arange(24)
    shift_coupled = np.where((h >= 6) & (h < 22), 1.0, 0.6)
    pd.DataFrame({'hour': h, 'industrial_shift_coupled': shift_coupled / shift_coupled.sum()}
                 ).to_csv(f"{OUT_DIR}/e2m2s_daily_charging_shapes.csv", index=False)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    report()
    sensitivity()
    write_outputs()
    print("Model run complete: outputs written to", OUT_DIR)


if __name__ == "__main__":
    main()
