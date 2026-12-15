"""Global sensitivity analysis: Monte Carlo uncertainty ranges and Sobol indices.

The one-at-a-time sensitivity (Fig. 4) varies each parameter alone. This script varies all uncertain inputs
together and decomposes the variance of the results into contributions of each input (Sobol indices).

Inputs (FACTORS below), each with a distribution that has its mode at the central value of the model:
  adoption              position in the weighted distribution of market forecasts, P10..P90
                        (q = 0.1 / 0.5 / 0.9 reproduce the Low / Medium / High scenarios)
  forecast translation  weighting by publication year, Europe's share of the global fleet (workplaces,
                        households), household share assumed for UBS and Roland Berger, service life used to
                        convert shipment forecasts to installed bases
  engineering           productivity, real-world adjustment factor, walking and driving power, arm and load
                        increments, onboard computing, active-power trend, idle-mode and switched-off power, idle-mode
                        time, operating shifts, charging efficiency, health robots kept in idle mode, wheeled share
  household             share of light legged robots, hours switched off, households keeping the robot in idle mode,
                        household robot productivity, share of household work taken over, cleaning rebound
  charging              household charger power and charging rule (after evening housework, top-up, bedtime)
Outputs: demand in 2050 and 2035 (Europe-32, TWh/yr) and the addition to the evening peak in 2050 (GW).

Each evaluation recalibrates the adoption targets for the sampled forecast-translation inputs and q, and the 2035
anchor (in robots) also for the sampled productivity, shifts and powers, using the same formulas as the model; it
then runs the model's own run_model() for that one scenario. Europe's share of the 2035 installed base moves with its
share of workplace robots (10% and 12% at central values). At the central values it reproduces the published
scenarios (checked by --check).

Usage (from the repository root):
  python src/global_sensitivity.py --check            reproduce the three scenarios at central values
  python src/global_sensitivity.py --n 512 --workers 8
      Sobol indices with n base samples (n (d + 2) model runs, d = number of inputs) and a Monte Carlo of
      the Medium scenario (q fixed at P50) with --mc samples (default 1024). Writes results/gsa/ and
      figures/figS_global_sensitivity.png.
Requires scipy (>= 1.11, for scipy.stats.sobol_indices).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import household_charging as HCH  # noqa: E402
from model_loader import load_model  # noqa: E402

RULES = ('after_work', 'top_up', 'bedtime')


def tri(lo, mode, hi):
    return stats.triang((mode - lo) / (hi - lo), loc=lo, scale=hi - lo)


class LogTri:
    """Triangular in log space: a range symmetric in ratio terms (e.g. 0.75 x/÷ 1.5)."""
    def __init__(self, lo, mode, hi):
        self._t = tri(np.log(lo), np.log(mode), np.log(hi)); self._b = (lo, hi)
        self.dist = type('LogTriangular', (), {'name': 'log-triangular'})()

    def ppf(self, q):
        return np.exp(self._t.ppf(q))

    def support(self):
        return self._b


# name, distribution, central value, group, label
FACTORS = [
    ('q_adoption', stats.uniform(0.1, 0.8), 0.5, 'Adoption', 'Adoption (position between P10 and P90 of forecasts)'),
    ('recency_base', LogTri(0.5, 1.0, 2.0), 1.0, 'Forecast translation', 'Weighting by publication year (0.5 = halving, 1 = equal, 2 = doubling per year)'),
    ('europe_share_ind', tri(0.07, 0.12, 0.17), 0.12, 'Forecast translation', "Europe's share of global workplace robots"),
    ('europe_share_hh', tri(0.075, 0.167, 0.25), 0.167, 'Forecast translation', "Europe's share of global household robots"),
    ('hh_split_assumed', tri(0.2, 0.4, 0.6), 0.4, 'Forecast translation', 'Household share assumed for UBS and Roland Berger'),
    ('service_life_mult', tri(0.75, 1.0, 1.5), 1.0, 'Forecast translation', 'Service life for shipment forecasts (×5/8 years)'),
    ('theta', LogTri(0.5, 0.75, 1.125), 0.75, 'Engineering', 'Commercial robot productivity'),
    ('k_field', tri(1.0, 1.15, 1.3), 1.15, 'Engineering', 'Real-world adjustment factor on measured power'),
    ('walk_full_kw', tri(0.333, 0.40, 0.53), 0.40, 'Engineering', 'Walking power, full-size legged class (kW)'),
    ('drive_svc_kw', tri(0.27, 0.31, 0.35), 0.31, 'Engineering', 'Driving power, wheeled service class (kW)'),
    ('inc_mult', tri(0.5, 1.0, 2.0), 1.0, 'Engineering', 'Arm and load increments (multiple)'),
    ('comp_mult', LogTri(0.6, 1.0, 1.6), 1.0, 'Engineering', 'Onboard AI computing (multiple of 100 W; 70 W light legged)'),
    ('eff_gain', tri(-0.01, 0.0, 0.01), 0.0, 'Engineering', 'Annual decline in active power'),
    ('idle_mult', tri(2 / 3, 1.0, 4 / 3), 1.0, 'Engineering', 'Idle-mode power (multiple of 0.15 / 0.10 kW)'),
    ('off_kw', tri(0.0, 0.002, 0.005), 0.002, 'Engineering', 'Power when switched off (kW)'),
    ('idle_work_share', tri(0.0, 0.10, 0.5), 0.10, 'Engineering', 'Idle-mode time of commercial robots (share of working time)'),
    ('shifts_mult', tri(0.75, 1.0, 1.5), 1.0, 'Engineering', 'Operating shifts (multiple of central)'),
    ('charge_eff', tri(0.85, 0.90, 0.95), 0.90, 'Engineering', 'Charging efficiency'),
    ('health_ready', tri(0.0, 0.5, 1.0), 0.5, 'Engineering', 'Health and social work robots in idle mode off-shift'),
    ('wheeled_shift', tri(-0.2, 0.0, 0.2), 0.0, 'Engineering', 'Wheeled share in mixed sectors (shift)'),
    ('hh_light_share', tri(0.0, 0.3, 0.6), 0.3, 'Household', 'Share of light legged household robots'),
    ('hh_off_h', tri(8.0, 12.0, 16.0), 12.0, 'Household', 'Hours per day a household robot is switched off'),
    ('hh_care_ready', tri(0.0, 0.2, 0.5), 0.2, 'Household', 'Households keeping the robot in idle mode instead'),
    ('theta_home', tri(0.6, 0.75, 0.9), 0.75, 'Household', 'Household robot productivity'),
    ('hh_work_share', tri(-1.0, 0.0, 1.0), 0.0, 'Household', 'Share of household work taken over (36–56%)'),
    ('hh_rebound', tri(0.0, 0.0, 0.44), 0.0, 'Household', 'Cleaning rebound'),
    ('charger_kw', stats.uniform(1.0, 1.0), 1.0, 'Charging', 'Household charger power (kW)'),
    ('charging_rule', stats.uniform(0.0, 1.0), 1 / 6, 'Charging', 'Charging rule (after housework / top-up / bedtime)'),
]
NAMES = [f[0] for f in FACTORS]
# inputs that are model parameters (BASE_PARAMS keys)
P_KEYS = ('theta', 'k_field', 'walk_full_kw', 'drive_svc_kw', 'inc_mult', 'comp_mult', 'eff_gain', 'idle_mult', 'off_kw',
          'shifts_mult', 'charge_eff', 'hh_light_share', 'hh_off_h', 'hh_care_ready', 'idle_work_share', 'health_ready',
          'wheeled_shift', 'theta_home', 'hh_rebound')
OUTPUTS = ['demand_2050_twh', 'peak_2050_gw', 'demand_2035_twh']
Q_POINTS = (0.1, 0.5, 0.9)
CENTRAL_MEDIUM = 124.02                  # TWh, Medium scenario in 2050 (model central case)
SC_NAMES = ('Low', 'Medium', 'High')

S = {}   # per-process state: model namespace and precomputed arrays


def load():
    """Load the model once per process and keep its namespace and precomputed arrays."""
    if S:
        return
    M = load_model()
    S['M'] = M
    S['ref'] = {sc: {k: dict(M[k][sc]) if isinstance(M[k][sc], dict) else M[k][sc]
                     for k in ('TARGETS', 'REALISATION_2050', 'RES_SCENARIOS', 'SHARE_2035_OF_2050')} for sc in SC_NAMES}
    S['ref_tot'] = {sc: {k: float(M['tot2050'][sc][k]) for k in ('ind_twh', 'res_twh')} for sc in SC_NAMES}
    S['ceiling'] = [M['LONG_RUN_CEILING'][sc] for sc in SC_NAMES]
    S['satmult'] = [M['RES_SAT_MULT'][sc] for sc in SC_NAMES]
    # employment rows for the 2050 multiplier (as _worker_eq_share)
    er = M['emp_rows']
    S['emp'] = np.nan_to_num(er['Employed Persons'].values.astype(float))
    S['H'] = np.array([M['_H'](c, s) for c, s in zip(er['Country'], er['Economic Sector (NACE Rev. 2)'])])
    S['wave'] = np.array([M['SECTOR_PARAMS'][s][0] for s in er['Economic Sector (NACE Rev. 2)']])
    # rows for the 2035 calibration (as europe_fleet_2035); robots per substituted share are recomputed for each draw
    _, S['cal_H'], S['cal_wave'] = M['calibration_rows'](M['BASE_PARAMS'])
    # household time-use curves for the charging profiles
    curves, wave = HCH.load_tempograms(ROOT / 'data/eurostat/tus_00startime.xlsx', ROOT / 'data/eurostat/tus_20startime.csv.gz')
    S['cur'] = {c: HCH.curves_for(c, curves, wave)[0] for c in M['valid_countries']}
    S['start'] = {c: {'after_work': HCH.end_of_work_distribution(cur[HCH.HC]),
                      'bedtime': HCH.bedtime_distribution(cur[HCH.PC])} for c, cur in S['cur'].items()}
    h = np.arange(24)
    shift = np.where((h >= 6) & (h < 22), 1.0, 0.6)
    S['shift19'] = (shift / shift.sum())[19]
    S['i50'] = int(M['idx_2050'])
    S['i35'] = int(np.where(M['years'] == 2035)[0][0])
    S['hh_base'] = {k: dict(M['HH_SHARES'][k]) for k in ('delphi_10y', 'hertog_mean', 'hertog_fo')}


def _anchored_at(L, t35, t50, year, years_base=2025):
    """M['anchored_logistic'] evaluated at one year, vectorised over arrays of L, t35, t50."""
    L, t35, t50 = np.broadcast_arrays(np.asarray(L, float), np.asarray(t35, float), np.asarray(t50, float))
    out = np.zeros(L.shape)
    ok = (L > 0) & (t50 > 0)
    L, t35, t50 = L[ok], t35[ok], t50[ok]
    t50 = np.minimum(t50, 0.97 * L)
    t35 = np.minimum(np.maximum(t35, 1e-6), 0.9 * t50)
    a35, a50 = np.log(L / t35 - 1), np.log(L / t50 - 1)
    k = (a35 - a50) / 15.0
    t0 = 2050 + a50 / k
    f = lambda x: L / (1 + np.exp(-k * (x - t0)))
    out[ok] = np.maximum(f(year) - f(years_base), 0) * t50 / (f(2050) - f(years_base))
    return out


def calibrate(x):
    """Adoption targets for one sampled scenario, with the model's calibration formulas."""
    M = S['M']
    q = x['q_adoption']
    wq = lambda vals, wts: M['weighted_quantile'](vals, wts, q)
    life = x['service_life_mult']
    # 2050 targets from the market reports
    ind, hh, wts = [], [], []
    for r in M['REPORTS']:
        name = r['name']
        stock = r['stock']
        hh_share = r['hh_share']
        if name.startswith('Roland Berger'):
            ship = M['RB_SHIP_BASE'] if 'baseline' in name else M['RB_SHIP_OPT']
            stock = M['installed_from_shipments'](ship, life=8 * life, year=2050)
        if name.startswith(('UBS', 'Roland Berger')):
            hh_share = x['hh_split_assumed']
        i_eu = stock * (1 - hh_share) * x['europe_share_ind']
        h_eu = stock * hh_share * x['europe_share_hh']
        ind.append(i_eu / M['emp_total_modelled'])
        hh.append(h_eu / M['total_households'])
        wts.append(x['recency_base'] ** (r['year'] - 2024) * r['w'])
    t_ind, t_hh = wq(ind, wts), wq(hh, wts)
    ceiling = float(np.interp(q, Q_POINTS, S['ceiling']))
    satmult = float(np.interp(q, Q_POINTS, S['satmult']))
    shape = np.array([M['WAVE_SHAPE'][w] for w in S['wave']])
    share = lambda m: (S['emp'] * S['H'] * np.minimum(m * shape, 0.97 * ceiling)).sum() / M['emp_total_modelled']
    if t_ind >= share(10.0):
        m = 10.0
    else:
        lo, hi = 0.0, 10.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if share(mid) < t_ind else (lo, mid)
        m = 0.5 * (lo + hi)
    real = {w: min(m * f, 0.97 * ceiling) for w, f in M['WAVE_SHAPE'].items()}
    res = {'target_2050': t_hh, 'L': min(0.95, max(t_hh * satmult, t_hh / 0.9))}
    # 2035 anchor from the reports' installed bases in 2035
    st35, w35 = [], []
    for r in M['REPORTS_2035']:
        name, stock = r['name'], r['stock']
        if name.startswith('Goldman'):
            stock = M['installed_from_shipments']({2035: M['GS_SHIP_2035']}, life=5 * life)
        elif name.startswith('Roland Berger'):
            ship = M['RB_SHIP_BASE'] if 'baseline' in name else M['RB_SHIP_OPT']
            stock = M['installed_from_shipments'](ship, life=8 * life)
        elif name.startswith('BofA'):
            stock = sum(v for t, v in M['_BOFA_SHIP'].items() if t > 2035 - 8 * life)
        st35.append(stock / 1e6)
        w35.append(x['recency_base'] ** (r['year'] - 2024) * r['w'])
    # 2035 Europe share moves with the workplace share (central 10% in 2035, 12% in 2050)
    target35 = x['europe_share_ind'] * M['EUROPE_SHARE_2035'] / M['EUROPE_SHARE_IND'] * wq(st35, w35) * 1e6
    scale35 = np.array([M['WAVE_2035_SCALE'][w] for w in S['cal_wave']])
    realw = np.array([real[w] for w in S['cal_wave']])
    # robots per substituted share with this draw's productivity, shifts and powers (recharge limit), as in the model
    cal_f = M['calibration_rows']({**M['BASE_PARAMS'], **{k: x[k] for k in P_KEYS}})[0]

    def fleet35(rho):
        ind_ = (cal_f * _anchored_at(S['cal_H'] * ceiling, S['cal_H'] * realw * rho * scale35,
                                          S['cal_H'] * realw, 2035)).sum()
        return ind_ + M['total_households'] * float(_anchored_at([res['L']], [t_hh * rho], [t_hh], 2035)[0])
    lo, hi = 1e-4, 0.3
    for _ in range(50):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if fleet35(mid) < target35 else (lo, mid)
    rho = float(np.sqrt(lo * hi))
    return {'TARGETS': {'ind_share': t_ind, 'hh_share': t_hh}, 'REALISATION_2050': real, 'RES_SCENARIOS': res,
            'SHARE_2035_OF_2050': rho, 'ceiling': ceiling}


def household_shares(u):
    """Share of household work taken over in 2050: u = -1 Delphi 10-year, 0 Hertog mean (central), 1 Frey-Osborne."""
    b = S['hh_base']
    lo, mid, hi = b['delphi_10y'], b['hertog_mean'], b['hertog_fo']
    if u <= 0:
        return {k: mid[k] + u * (mid[k] - lo[k]) for k in mid}
    return {k: mid[k] + u * (hi[k] - mid[k]) for k in mid}


def evaluate_path(xv):
    """Total demand (TWh) in every model year for one input vector (for the ranges within each scenario, Supplementary Fig. 2c)."""
    x, P, R, sc = _setup_and_run(xv)
    return np.array([sum(R[c][sc]['ind_twh'][i] + R[c][sc]['res_twh'][i] for c in R) for i in range(len(S['M']['years']))])


def _setup_and_run(xv):
    load()
    M = S['M']
    x = dict(zip(NAMES, map(float, xv)))
    cal = calibrate(x)
    sc = 'GSA'
    M['scenarios'] = {sc: {}}
    M['LONG_RUN_CEILING'][sc] = cal['ceiling']
    M['REALISATION_2050'][sc] = cal['REALISATION_2050']
    M['RES_SCENARIOS'][sc] = cal['RES_SCENARIOS']
    M['SHARE_2035_OF_2050'][sc] = cal['SHARE_2035_OF_2050']
    M['HH_SHARES']['gsa'] = household_shares(x['hh_work_share'])
    P = {k: x[k] for k in P_KEYS}
    P['hh_share_2050'] = 'gsa'
    R = M['run_model'](P)
    return x, P, R, sc


def evaluate(xv):
    """Model outputs for one input vector (array in FACTORS order)."""
    x, P, R, sc = _setup_and_run(xv)
    M = S['M']
    i50, i35 = S['i50'], S['i35']
    ind50 = sum(R[c][sc]['ind_twh'][i50] for c in R)
    res50 = sum(R[c][sc]['res_twh'][i50] for c in R)
    d35 = sum(R[c][sc]['ind_twh'][i35] + R[c][sc]['res_twh'][i35] for c in R)
    # evening-peak addition: commercial shift-coupled + household by charging rule (18:00-19:00 UTC)
    PP = {**M['BASE_PARAMS'], **P}
    shares = M['hh_share_path'](PP)
    p_act = M['hh_active_power'](PP, (1 - PP['eff_gain']) ** 25)
    rule = RULES[min(int(x['charging_rule'] * 3), 2)]
    kw = x['charger_kw']
    pu = slice(HCH.PEAK_UTC[0] * 6, HCH.PEAK_UTC[1] * 6)
    hh_gw = 0.0
    for c in R:
        a_h = float(M['hh_active_hours'](c, PP, shares)[i50])
        ih_, pi_, oh_, po_ = M['hh_nonwork'](PP, a_h)
        a, e = HCH.robot_day(S['cur'][c], a_h, float(ih_), p_act, float(pi_), float(po_))
        if rule == 'top_up':
            prof = HCH._top_up(a, e, PP['charge_eff'], kw)
        else:                                       # one session for the housework energy, the rest from the dock
            e_work, dock = HCH.dock_split(a, e, p_act, PP['charge_eff'])
            prof = HCH._sessions(S['start'][c][rule], e_work, kw, dock) + dock
        hh_gw += HCH.to_utc(prof, c)[pu].mean() * R[c][sc]['ry_res'][i50] / 1e6     # 2050 robot-years, as for energy
    # commercial load on a working day (the peak day): work-related energy scaled by the working-day factor
    ind_wd = sum(R[c][sc]['ind_twh'][i50] + R[c][sc]['ind_twh_wd_extra'][i50] for c in R)
    peak = ind_wd * 1e3 / 365 * S['shift19'] + hh_gw
    return np.array([ind50 + res50, peak, d35])


def central(**kw):
    x = {f[0]: f[2] for f in FACTORS}
    x.update(kw)
    return np.array([x[n] for n in NAMES])


def check():
    """At central values, q = 0.1/0.5/0.9 must reproduce the three scenarios of the model."""
    load()
    ok = True
    for q, sc in zip(Q_POINTS, SC_NAMES):
        cal = calibrate(dict(zip(NAMES, central(q_adoption=q))))
        ref = S['ref'][sc]
        for k, a, b in (('ind target', cal['TARGETS']['ind_share'], ref['TARGETS']['ind_share']),
                        ('hh target', cal['TARGETS']['hh_share'], ref['TARGETS']['hh_share']),
                        ('2035 rho', cal['SHARE_2035_OF_2050'], ref['SHARE_2035_OF_2050'])):
            if abs(a - b) > 1e-9 * max(1, abs(b)):
                print(f'  {sc}: {k} {a} != {b}'); ok = False
        t0 = time.time()
        y = evaluate(central(q_adoption=q))
        dt = time.time() - t0
        tot = S['ref_tot'][sc]['ind_twh'] + S['ref_tot'][sc]['res_twh']
        print(f'{sc:12s} demand 2050 {y[0]:7.2f} TWh (model {tot:7.2f}) | evening peak, after housework 1 kW {y[1]:5.2f} GW'
              f' | 2035 {y[2]:5.2f} TWh | {dt:.2f} s per run')
        ok &= abs(y[0] - tot) < 1e-6 * tot
    return ok


def _batch(X):
    return np.array([evaluate(x) for x in X])


def _batch_path(X):
    return np.array([evaluate_path(x) for x in X])


def mc_draws(mc, seed):
    """The Monte Carlo input draws (scrambled Sobol' sequence), identical for all scenarios and analyses."""
    qs = stats.qmc.Sobol(d=len(NAMES), scramble=True, seed=seed).random(mc)
    return np.column_stack([FACTORS[i][1].ppf(qs[:, i]) for i in range(len(NAMES))])


def mc_paths(mc, workers, seed=2026):
    """Percentiles of total demand by year for each scenario (same draws as the Monte Carlo), for Supplementary Fig. 2c."""
    load()
    out = ROOT / 'results' / 'gsa'
    pool = Pool(workers, initializer=load) if workers > 1 else None
    X0 = mc_draws(mc, seed)
    years = S['M']['years']
    rows = []
    for q, sc in zip(Q_POINTS, SC_NAMES):
        X = X0.copy()
        X[:, NAMES.index('q_adoption')] = q
        t0 = time.time()
        if pool:
            k = workers * 4
            parts = pool.map(_batch_path, [X[i::k] for i in range(k)])
            Y = np.empty((len(X), len(years)))
            for i, r in enumerate(parts):
                Y[i::k] = r
        else:
            Y = _batch_path(X)
        print(f'  {sc}: {len(X)} model runs in {time.time() - t0:.0f} s', flush=True)
        for j, y in enumerate(years):
            p = np.percentile(Y[:, j], (5, 25, 50, 75, 95))
            rows.append({'scenario': sc, 'year': int(y), 'p5': p[0], 'p25': p[1], 'p50': p[2], 'p75': p[3], 'p95': p[4]})
        mc_file = out / f'monte_carlo_{sc.lower()}.csv'      # consistency with the stored 2050 Monte Carlo
        if mc_file.exists() and len(pd.read_csv(mc_file)) == mc:
            ref = pd.read_csv(mc_file)['demand_2050_twh'].to_numpy()
            dev = np.max(np.abs(Y[:, int(np.where(years == 2050)[0][0])] - ref) / ref)
            print(f'    2050 values match the stored Monte Carlo to {dev:.1e} (relative)')
    if pool:
        pool.close()
    pd.DataFrame(rows).to_csv(out / 'monte_carlo_paths.csv', index=False, float_format='%.4f')


def write_factors(out):
    """Table of inputs and distributions (Supplementary Table)."""
    rows = []
    for name, d, c, group, label in FACTORS:
        lo, hi = d.support()
        kind = 'triangular' if d.dist.name == 'triang' else d.dist.name
        rows.append({'group': group, 'input': label, 'name': name, 'distribution': kind,
                     'low': round(float(lo), 4), 'mode_or_central': round(float(c), 4), 'high': round(float(hi), 4)})
    pd.DataFrame(rows).to_csv(out / 'factors.csv', index=False)


def _pool_eval(pool, workers, X):
    """Evaluate the model for the rows of X (full input vectors), in parallel."""
    t0 = time.time()
    if pool:
        k = workers * 4
        res = pool.map(_batch, [X[i::k] for i in range(k)])
        Y = np.empty((len(X), len(OUTPUTS)))
        for i, r in enumerate(res):
            Y[i::k] = r
    else:
        Y = _batch(X)
    print(f'  {len(X)} model runs in {time.time() - t0:.0f} s', flush=True)
    return Y


def sobol(active, fixed, n, pool, workers, seed):
    """Sobol indices for the inputs in `active` (others fixed at `fixed` values), Saltelli sampling."""
    idx = [NAMES.index(a) for a in active]
    base = central(**fixed)
    store = {'X': [], 'Y': []}

    def func(Xa):                         # Xa: (d_active, m) -> (outputs, m)
        X = np.tile(base, (Xa.shape[1], 1))
        X[:, idx] = Xa.T
        Y = _pool_eval(pool, workers, X)
        store['X'].append(X.copy())
        store['Y'].append(Y.copy())       # copy: scipy centres the returned outputs in place
        return Y.T
    res = stats.sobol_indices(func=func, n=n, dists=[FACTORS[i][1] for i in idx], rng=np.random.default_rng(seed))
    boot = res.bootstrap(confidence_level=0.95, n_resamples=999)
    rows = []
    for j, o in enumerate(OUTPUTS):
        for k, i in enumerate(idx):
            name, _, _, group, label = FACTORS[i]
            rows.append({'output': o, 'factor': name, 'group': group, 'label': label,
                         'S1': res.first_order[j, k], 'S1_low': boot.first_order.confidence_interval.low[j, k],
                         'S1_high': boot.first_order.confidence_interval.high[j, k],
                         'ST': res.total_order[j, k], 'ST_low': boot.total_order.confidence_interval.low[j, k],
                         'ST_high': boot.total_order.confidence_interval.high[j, k]})
    AB = pd.DataFrame(np.hstack([np.vstack(store['X'])[:2 * n], np.vstack(store['Y'])[:2 * n]]), columns=NAMES + OUTPUTS)
    return pd.DataFrame(rows), AB


def run(n, n_all, mc, workers, seed=2026):
    out = ROOT / 'results' / 'gsa'
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob('*.csv'):
        f.unlink()
    write_factors(out)
    pool = Pool(workers, initializer=load) if workers > 1 else None
    others = [nm for nm in NAMES if nm != 'q_adoption']
    summ = {'seed': seed, 'inputs': len(NAMES)}

    # 1) Sobol indices within the Medium scenario (adoption fixed at P50)
    print(f'Sobol, Medium scenario: {len(others)} inputs, n = {n} -> {n * (len(others) + 2)} model runs', flush=True)
    sob_m, ab_m = sobol(others, {'q_adoption': 0.5}, n, pool, workers, seed)
    sob_m.to_csv(out / 'sobol_medium.csv', index=False, float_format='%.4f')
    ab_m.to_csv(out / 'sobol_medium_samples_AB.csv', index=False, float_format='%.6g')
    summ['sobol_medium'] = {'n': n, 'model_runs': n * (len(others) + 2),
                              'sum_S1': {o: round(float(sob_m[sob_m.output == o].S1.sum()), 3) for o in OUTPUTS}}

    # 2) Monte Carlo for each scenario: all inputs except adoption, same quasi-random draws for all three
    print(f'Monte Carlo, three scenarios: 3 x {mc} model runs', flush=True)
    X0 = mc_draws(mc, seed)
    summ['monte_carlo'] = {}
    for q, sc in zip(Q_POINTS, SC_NAMES):
        X = X0.copy()
        X[:, NAMES.index('q_adoption')] = q
        Y = _pool_eval(pool, workers, X)
        df = pd.DataFrame(np.hstack([X, Y]), columns=NAMES + OUTPUTS)
        df.to_csv(out / f'monte_carlo_{sc.lower()}.csv', index=False, float_format='%.6g')
        summ['monte_carlo'][sc] = {o: {p: round(float(np.percentile(df[o], p)), 2) for p in (5, 25, 50, 75, 95)}
                                   for o in OUTPUTS}

    # 3) Sobol indices over all inputs including adoption (uniform P10-P90), for the Supplementary
    if n_all:
        print(f'Sobol, all inputs: {len(NAMES)} inputs, n = {n_all} -> {n_all * (len(NAMES) + 2)} model runs', flush=True)
        sob_a, ab_a = sobol(NAMES, {}, n_all, pool, workers, seed + 1)
        sob_a.to_csv(out / 'sobol_all_inputs.csv', index=False, float_format='%.4f')
        ab_a.to_csv(out / 'sobol_all_inputs_samples_AB.csv', index=False, float_format='%.6g')
        summ['sobol_all_inputs'] = {'n': n_all, 'model_runs': n_all * (len(NAMES) + 2),
                                    'adoption_ST': {o: round(float(sob_a[(sob_a.output == o) & (sob_a.factor == 'q_adoption')].ST.iloc[0]), 3)
                                                    for o in OUTPUTS}}
    if pool:
        pool.close()
    (out / 'summary.json').write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding='utf-8')
    # 4) the same Monte Carlo draws with demand in every year, for Supplementary Fig. 2c
    print(f'Monte Carlo trajectories, three scenarios: 3 x {mc} model runs', flush=True)
    mc_paths(mc, workers, seed)
    plot()
    print(json.dumps(summ, indent=1, ensure_ascii=False))


def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    out = ROOT / 'results' / 'gsa'
    sob = pd.read_csv(out / 'sobol_medium.csv')
    fam = 'Arial' if any('Arial' in f.name for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
    plt.rcParams.update({'font.family': fam, 'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': 0.6, 'savefig.dpi': 400, 'legend.frameon': False})
    BLUE, LIGHT, INK2, GRID = '#0072b2', '#a6d2ee', '#52514e', '#e4e3df'
    # a, b: Sobol indices; c: demand within each scenario, Monte Carlo percentiles (results/gsa/monte_carlo_paths.csv)
    # laid out on a fixed 183 mm (7.2 in) canvas, Nature's double-column width; bold panel letters as in the
    # main figures; panel c spans the full width
    plt.rcParams.update({'pdf.fonttype': 42})
    FW, FH = 7.2, 6.05
    fig = plt.figure(figsize=(FW, FH))
    ax_ = lambda l, b, w, h: fig.add_axes([l / FW, b / FH, w / FW, h / FH])
    def letter(x_in, y_in, s):
        fig.text(x_in / FW, y_in / FH, s, fontsize=8, fontweight='bold', va='bottom', ha='left')
    SHORT = {'Weighting by publication year (0.5 = halving, 1 = equal, 2 = doubling per year)':
             'Weighting by publication year (halving to doubling per year)'}
    LBL_W, BAR_W, GAP, TOP0, TOP1 = 2.62, 2.0, 0.32, 2.85, 5.72
    axs = [ax_(LBL_W, TOP0, BAR_W, TOP1 - TOP0), ax_(LBL_W + BAR_W + GAP, TOP0, BAR_W, TOP1 - TOP0)]
    order = sob[sob.output == 'demand_2050_twh'].sort_values('ST')['factor'].tolist()
    lab = dict(zip(sob.factor, sob.label))
    lab.update({f_[0]: f_[4] for f_ in FACTORS})   # current wording ('idle mode') over labels stored in the CSV
    y = np.arange(len(order))
    for k, (o, ttl) in enumerate([('demand_2050_twh', 'Demand in 2050, Medium'),
                                  ('peak_2050_gw', 'Evening-peak addition in 2050, Medium')]):
        ax = axs[k]
        d = sob[sob.output == o].set_index('factor').loc[order]
        xmax = max(0.05, float(np.ceil(d['ST_high'].max() * 10) / 10))
        ax.barh(y, d['ST'], 0.7, color=LIGHT, label='Total effect (S$_T$)')
        ax.barh(y, d['S1'].clip(lower=0), 0.38, color=BLUE, label='First order (S$_1$)')
        ax.errorbar(d['ST'], y, xerr=[d['ST'] - d['ST_low'], d['ST_high'] - d['ST']], fmt='none', ecolor=INK2,
                    lw=0.5, capsize=1)
        ax.set_yticks(y)
        ax.set_yticklabels([SHORT.get(lab[f], lab[f]) for f in order] if k == 0 else [])
        ax.set_xlim(0, xmax); ax.set_ylim(-0.7, len(order) - 0.3)
        ax.set_title(ttl, loc='left', fontsize=7)
        ax.set_xlabel('Sobol index')
        ax.tick_params(axis='y', length=0, labelsize=5.8)
        ax.tick_params(axis='x', labelsize=6.5)
        ax.grid(axis='x', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        if k == 0:
            ax.legend(loc='lower right', fontsize=6)
    letter(0.02, TOP1 + 0.06, 'a'); letter(LBL_W + BAR_W + GAP - 0.18, TOP1 + 0.06, 'b')
    f = out / 'monte_carlo_paths.csv'
    if f.exists():
        mc = pd.read_csv(f)
        COL = {'Low': '#9fd3c7', 'Medium': '#2c8c7d', 'High': '#134e46'}
        CL, CB, CH, CG = 0.62, 0.78, 1.22, 0.42
        CW = (FW - CL - 0.24 - 2 * CG) / 3      # right margin keeps the last tick label ('2060') on the canvas
        letter(0.02, CB + CH + 0.30, 'c')
        fig.text(0.2 / FW, (CB + CH + 0.30) / FH, 'Demand within each scenario (Monte Carlo, all inputs except adoption varied)',
                 fontsize=7, va='bottom', ha='left')
        for k, sc in enumerate(('Low', 'Medium', 'High')):
            scl = sc
            ax = ax_(CL + k * (CW + CG), CB, CW, CH)
            d = mc[(mc.scenario == sc) & (mc.year <= 2060)]
            ax.fill_between(d.year, d.p5, d.p95, color=COL[sc], alpha=0.18, lw=0, label='5th–95th percentile')
            ax.fill_between(d.year, d.p25, d.p75, color=COL[sc], alpha=0.38, lw=0, label='25th–75th percentile')
            ax.plot(d.year, d.p50, color=COL[sc], lw=1.3, label='Median')
            e = d[d.year == 2050].iloc[0]; e6 = d[d.year == 2060].iloc[0]
            ax.set_title(f'{scl}', loc='left', fontsize=6.8)
            ax.text(0.04, 0.92, f'2050: {e.p5:.0f}–{e.p95:.0f} TWh\n2060: {e6.p5:.0f}–{e6.p95:.0f} TWh', transform=ax.transAxes, fontsize=6, va='top', color=INK2, linespacing=1.3)
            ax.axvline(2050, color='#8a8983', lw=0.6, ls=':', zorder=0)
            ax.set_xlim(2025, 2060); ax.set_xticks([2030, 2040, 2050, 2060]); ax.set_ylim(0, None)
            ax.tick_params(labelsize=6); ax.grid(axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
            if k == 0:
                ax.set_ylabel('Demand (TWh yr$^{-1}$)', fontsize=6.5)
            if k == 1:
                ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=6, handlelength=1.6)
    fig.savefig(ROOT / 'figures' / 'figS_global_sensitivity.png')
    fig.savefig(ROOT / 'figures' / 'figS_global_sensitivity.pdf')
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true', help='reproduce the three scenarios at central values')
    ap.add_argument('--n', type=int, default=1024, help='Sobol base sample size within the Medium scenario (power of 2)')
    ap.add_argument('--n-all', type=int, default=512, help='Sobol base sample size with adoption varied (0 = skip)')
    ap.add_argument('--mc', type=int, default=2048, help='Monte Carlo samples per scenario')
    ap.add_argument('--workers', type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument('--plot-only', action='store_true', help='redraw the figure from results/gsa/')
    ap.add_argument('--paths-only', action='store_true', help='only the Monte Carlo trajectories (Supplementary Fig. 2c)')
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if check() else 1)
    if a.paths_only:
        mc_paths(a.mc, a.workers)
        sys.exit(0)
    if a.plot_only:
        write_factors(ROOT / 'results' / 'gsa')
        plot()
        sys.exit(0)
    run(a.n, a.n_all, a.mc, a.workers)
