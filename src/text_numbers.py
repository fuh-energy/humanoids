"""Numbers quoted in the manuscript text that are not in results/numbers.json.

Writes results/text_numbers.json: worker-equivalents per robot, labour-gap breakdown, Table 1 power by use, energy
per robot-year, kWh per replaced hour of human work, charging feasibility, standby share of demand, effects of single
assumptions, the 46-week case, the value of shifting household charging, which forecast sets which target, and
comparison values behind qualitative statements.
Run from the repository root after run_all.py:  python src/text_numbers.py
"""
import copy, json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from model_loader import load_model
import household_charging as HCH
SC = ('Low', 'Medium', 'High')
HEAVY = ('Manufacturing', 'Electricity, gas, steam and air conditioning supply', 'Transportation and storage',
         'Agriculture, forestry and fishing', 'Mining and quarrying',
         'Water supply; sewerage, waste management and remediation activities', 'Construction')


def r(x, n=2):
    return round(float(x), n)


def main():
    M = load_model(); P = dict(M['BASE_PARAMS']); years = M['years']; i = int(M['idx_2050'])
    res = M['run_model']()
    tot = lambda R, s, k=('ind_twh', 'res_twh'): sum(R[c][s][q][i] for c in R for q in k)
    out = {'version': '1.0.0'}
    # worker-equivalents per robot, kWh per robot-year
    out['worker_equivalents_per_commercial_robot_2050'] = {s: r(sum(res[c][s]['worker_eq'][i] for c in res) / sum(res[c][s]['fleet_ind'][i] for c in res)) for s in SC}
    out['grid_kwh_per_robot_year_2050'] = {s: {'commercial': r(tot(res, s, ('ind_twh',)) * 1e9 / sum(res[c][s]['ry_ind'][i] for c in res), 0),
                                               'household': r(tot(res, s, ('res_twh',)) * 1e9 / sum(res[c][s]['ry_res'][i] for c in res), 0)} for s in SC}
    out['fleet_million_2050'] = {s: {'commercial': r(sum(res[c][s]['fleet_ind'][i] for c in res) / 1e6, 1),
                                     'household': r(sum(res[c][s]['fleet_res'][i] for c in res) / 1e6, 1)} for s in SC}
    out['commercial_share_of_demand_2050_pct'] = {s: r(100 * tot(res, s, ('ind_twh',)) / tot(res, s), 1) for s in SC}
    # labour gap: robot work share and gap filling (cell by cell vs pooled), by wave
    lg = {}
    for s in SC:
        we = sum(res[c][s]['worker_eq'][i] for c in res); gf = sum(res[c][s]['gapfill'][i] for c in res)
        emp = sum(res[c][s]['employment'] for c in res)
        lg[s] = {'robot_work_pct_of_employment': r(100 * we / emp, 1), 'gap_filled_pct_of_robot_work': r(100 * gf / we, 1),
                 'pooled_upper_bound_pct': r(100 * min(we / emp, M['LABOUR_GAP_2050']) / (we / emp), 1),
                 'robot_worker_equivalents_million': r(we / 1e6, 1), 'labour_gap_million': r(M['LABOUR_GAP_2050'] * emp / 1e6, 1)}
    # by wave: share of robot work and of the gap, Low scenario (explains cell-by-cell matching)
    ER = M['emp_rows']; wave = ER['Economic Sector (NACE Rev. 2)'].map(lambda x: M['SECTOR_PARAMS'][x][0] if x in M['SECTOR_PARAMS'] else None)
    for s in SC:
        real = M['REALISATION_2050'][s]
        we_w, gap_w = {}, {}
        for w in ('early', 'mid', 'late'):
            m = (wave == w).values
            emp_w = np.nan_to_num(ER['Employed Persons'].values[m].astype(float))
            H_w = np.array([M['_H'](c, x) for c, x in zip(ER['Country'].values[m], ER['Economic Sector (NACE Rev. 2)'].values[m])])
            pen = H_w * real[w]
            we_w[w] = float((emp_w * pen).sum()); gap_w[w] = float((emp_w * np.minimum(pen, M['LABOUR_GAP_2050'])).sum())
            lg[s][f'{w}_wave_robot_work_pct_of_wave_employment'] = r(100 * we_w[w] / emp_w.sum(), 1)
        lg[s]['share_of_robot_work_in_early_wave_pct'] = r(100 * we_w['early'] / sum(we_w.values()), 1)
    out['labour_gap_2050'] = lg
    # Table 1: power by use (grid side, central values, no trend)
    eta = P['charge_eff']
    def grp(sectors):
        v = [M['sector_power'](x, P) for x in sectors if x in M['SECTOR_PARAMS']]
        rng = lambda k: [r(min(t[k] for t in v) / eta, 3), r(max(t[k] for t in v) / eta, 3)]
        return {'working_kw': rng(0), 'waiting_kw': rng(1), 'idle_mode_kw': rng(3), 'switched_off_kw': r(P['off_kw'] / eta, 4)}
    svc = [x for x in M['SECTOR_PARAMS'] if x not in HEAVY and x != 'Activities of extraterritorial organisations and bodies']
    hw, hwt, hws, hid = M['hh_power'](P)
    out['table1_power_grid_kw'] = {'heavy_industry_logistics': grp(HEAVY), 'services_offices': grp(svc),
                                   'household': {'working_kw': r(hw / eta, 3), 'waiting_kw': r(hwt / eta, 3), 'idle_mode_kw': r(hid / eta, 3),
                                                 'switched_off_kw': r(P['off_kw'] / eta, 4)}}
    # kWh per replaced hour of human work (commercial, 2050, Medium): energy over robot-year-weighted human hours
    hh = 0.0
    for c in res:
        for _, row in M['df_merged_valid'][M['df_merged_valid']['Country'] == c].iterrows():
            sec = row['Economic Sector (NACE Rev. 2)']
            if sec not in M['SECTOR_PARAMS']:
                continue
            w, H, _ = M['SECTOR_PARAMS'][sec]; H = M['H_BY_COUNTRY'].get((c, sec), H)
            L_s, p50 = H * M['LONG_RUN_CEILING']['Medium'], H * M['REALISATION_2050']['Medium'][w]
            pen = M['anchored_logistic'](years, L_s, p50 * M['SHARE_2035_OF_2050']['Medium'] * M['WAVE_2035_SCALE'][w], p50)
            hh += M['exposure'](np.nan_to_num(row['Employed Persons']) * np.nan_to_num(row['Avg Weekly Hours']) * M['WEEKS_WORKED'] * pen)[i]
    out['commercial_kwh_per_replaced_human_hour_2050_medium'] = r(tot(res, 'Medium', ('ind_twh',)) * 1e9 / hh, 3)
    # charging feasibility (two-shift sectors, 2 kW chargers): slack between operating hours and the charging limit
    feas = {}
    for x, (w, H, shifts) in M['SECTOR_PARAMS'].items():
        if shifts < 2.0:
            continue
        pw, pwait, ws, pidle = M['sector_power'](x, P)
        ah = M['df_merged_valid'][M['df_merged_valid']['Economic Sector (NACE Rev. 2)'] == x]['Avg Weekly Hours'].mean() * M['WEEKS_WORKED']
        op = min(shifts * ah, M['MAX_ROBOT_HOURS'])
        pna = M['nonactive_power'](op, ws, pidle, P, x)
        amax = 365 * float(M['feasible_active_hours'](pw + ws * pwait, pna, eta, M['CHARGER_KW']['industrial'], ws))
        feas[x] = {'operating_h_per_day': r(op / 365, 1), 'max_feasible_h_per_day': r(amax / 365, 1), 'binds': bool(amax < op)}
    out['charging_feasibility_two_shift_2kw'] = feas
    # standby share of demand (Medium): ready (idle/damping) and switched-off energy
    nooff = M['run_model']({'off_kw': 0.0}); nostb = M['run_model']({'off_kw': 0.0, 'idle_mult': 0.0})
    sb = {}
    for k, lab in (('res_twh', 'household'), ('ind_twh', 'commercial')):
        t = tot(res, 'Medium', (k,)); o = tot(nooff, 'Medium', (k,)); n_ = tot(nostb, 'Medium', (k,))
        sb[lab] = {'standby_pct': r(100 * (t - n_) / t, 1), 'ready_pct': r(100 * (o - n_) / t, 1), 'off_pct': r(100 * (t - o) / t, 1)}
    t = tot(res, 'Medium'); n_ = tot(nostb, 'Medium'); sb['total_pct'] = r(100 * (t - n_) / t, 1)
    out['standby_share_of_demand_2050_medium'] = sb
    # single assumptions (Medium 2050)
    eff = {}
    for lab, o in (('optimised_10W_standby_all', {'std_opt': 1.0}), ('efficiency_gain_1pct_per_year', {'eff_gain': 0.01}),
                   ('computing_x0.6', {'comp_mult': 0.6}), ('computing_x1.6', {'comp_mult': 1.6})):
        R = M['run_model'](o)
        eff[lab] = {'medium_twh': r(tot(R, 'Medium'), 1), 'change_pct': r(100 * (tot(R, 'Medium') / tot(res, 'Medium') - 1), 1),
                    'household_kwh_per_robot_year': r(tot(R, 'Medium', ('res_twh',)) * 1e9 / sum(R[c]['Medium']['ry_res'][i] for c in R), 0)}
    cm0 = copy.deepcopy(M['CLASS_MIX'])
    M['CLASS_MIX'] = {x: {'legged_full': 1.0} for x in cm0}
    R = M['run_model'](); eff['class_mix_all_full_size_legged'] = {'medium_twh': r(tot(R, 'Medium'), 1)}
    M['CLASS_MIX'] = {x: ({'wheeled_ind': 1.0} if 'wheeled_ind' in m else {'wheeled_svc': 1.0} if 'wheeled_svc' in m else dict(m)) for x, m in cm0.items()}
    R = M['run_model'](); eff['class_mix_all_wheeled_where_mixed'] = {'medium_twh': r(tot(R, 'Medium'), 1)}
    M['CLASS_MIX'] = cm0
    out['single_assumption_effects_2050'] = eff
    # 46 instead of 52 working weeks a year (annual hours = weekly hours x weeks): the fleet is the same, commercial
    # robots work fewer hours
    R46 = load_model(WEEKS_WORKED=46)['results']
    out['weeks_worked_46_2050'] = {s: {'twh': r(tot(R46, s), 1), 'change_pct': r(100 * (tot(R46, s) / tot(res, s) - 1), 1),
                                       'commercial_change_pct': r(100 * (tot(R46, s, ('ind_twh',)) / tot(res, s, ('ind_twh',)) - 1), 1)}
                                   for s in SC}
    # which forecast sets which target (equal weights)
    rt = M['report_table'][['report', 'ind_share_of_employment', 'hh_share_of_households']].copy()
    out['forecast_shares_2050'] = {row['report']: {'employment_pct': r(100 * row['ind_share_of_employment'], 1),
                                                   'households_pct': r(100 * row['hh_share_of_households'], 1)} for _, row in rt.iterrows()}
    out['targets_2050_pct'] = {s: {'employment': r(100 * M['TARGETS'][s]['ind_share'], 1), 'households': r(100 * M['TARGETS'][s]['hh_share'], 1)} for s in SC}
    out['high_employment_reachable_pct'] = r(100 * M['_worker_eq_share'](10.0, 'High'), 1)
    out['global_installed_2035_million'] = {s: r(v, 2) for s, v in M['GLOBAL_2035_M'].items()}
    # comparison values (EU-27, growth 2025-2050)
    n = json.loads((ROOT / 'results' / 'numbers.json').read_text(encoding='utf-8'))
    eu50 = n['eu27']['demand_twh_2050']
    ty = M['TYNDP26']
    comp = {}
    for s in SC:
        comp[s] = {'eu27_twh_2050': r(eu50[s], 1),
                   'pct_of_tyndp_growth_total': r(100 * eu50[s] / ty['final_growth_2025'], 1) if 'final_growth_2025' in ty else None,
                   'pct_of_tyndp_dc_growth': r(100 * eu50[s] / ty['dc_growth_2025'], 1)}
    out['comparisons'] = comp
    out['household_share_of_avg_household_consumption_pct'] = r(100 * out['grid_kwh_per_robot_year_2050']['Medium']['household'] / 3500, 1)
    hk = out['grid_kwh_per_robot_year_2050']['Medium']['household']
    out['household_cost_eur_at_0.29'] = r(hk * 0.29, 0)
    # a charging rule moves only the housework energy recharged in the session (idle-mode and switched-off draw comes
    # from the grid as it occurs): its value per EUR 0.10/kWh evening-night price difference, 2050, Medium, weighted
    # by robot-years
    TC, TW = HCH.load_tempograms(ROOT / 'data/eurostat/tus_00startime.xlsx', ROOT / 'data/eurostat/tus_20startime.csv.gz')
    p_act = M['hh_active_power'](P, (1 - P['eff_gain']) ** (2050 - 2025)); sh = M['hh_share_path'](P)
    e_s = w_s = 0.0
    for c in res:
        a_h = float(M['hh_active_hours'](c, P, sh)[i]); ih, pi, oh, po = M['hh_nonwork'](P, a_h)
        a, e = HCH.robot_day(HCH.curves_for(c, TC, TW)[0], a_h, float(ih), p_act, float(pi), float(po))
        w = res[c]['Medium']['ry_res'][i]
        e_s += HCH.dock_split(a, e, p_act, P['charge_eff'])[0] * w; w_s += w
    out['household_session_kwh_per_day_2050_medium'] = r(e_s / w_s, 2)
    out['household_session_kwh_battery_2050_medium'] = r(e_s / w_s * P['charge_eff'], 2)    # the same at the battery
    out['household_saving_eur_per_0.10_spread'] = r(e_s / w_s * 365 * 0.10, 0)
    # annual electricity cost against the purchase price spread over the household service life (10 years)
    out['household_cost_share_of_annualised_price_pct'] = [r(100 * hk * 0.29 / (30000 / 10 * 0.92), 1), r(100 * hk * 0.29 / (20000 / 10 * 0.92), 1)]
    # Medium demand in 2050 (32 countries) next to Sweden's current final consumption (Results)
    out['medium_2050_twh_vs_sweden'] = {'medium_2050_twh': r(tot(res, 'Medium'), 1),
                                        'sweden_final_consumption_2024_twh': r(M['electricity_twh_dict']['Sweden'], 1)}
    # Supplementary Note 3: operating hours, service lives and implied sales
    sys.path.insert(0, str(ROOT / 'src'))
    from diffusion_variants import LIVES, sales as cohort_sales, CAR_MARKET_M, CAR_MIN_M, CAR_MAX_M
    fl = lambda R, s, k: sum(R[c][s][k] for c in R)
    op = {s: r(fl(res, s, 'robot_hours_ind')[i] / fl(res, s, 'fleet_ind')[i], 0) for s in SC}
    lc, lh = LIVES['central']
    fi50, fh50 = fl(res, 'Medium', 'fleet_ind')[i], fl(res, 'Medium', 'fleet_res')[i]
    out['service_life'] = {'commercial_operating_hours_per_year_2050': op,
                           'commercial_lifetime_operating_hours_central_medium': r(lc * op['Medium'], -2),
                           'fleet_weighted_life_years_2050_medium': r((lc * fi50 + lh * fh50) / (fi50 + fh50), 2)}
    def sales_2050(R, life_c, life_h):
        return (cohort_sales(fl(R, 'Medium', 'fleet_ind'), life_c)[i] + cohort_sales(fl(R, 'Medium', 'fleet_res'), life_h)[i]) / 1e6
    shifts = {'1.0': {'sales_million_life_fixed': r(sales_2050(res, lc, lh), 1), 'demand_twh': r(tot(res, 'Medium'), 1),
                      'commercial_fleet_million': r(fi50 / 1e6, 1)}}
    for m in (0.75, 1.5):
        R = M['run_model']({'shifts_mult': m})
        shifts[f'{m:g}'] = {'sales_million_life_fixed': r(sales_2050(R, lc, lh), 1),
                            'sales_million_life_scaled_to_hours': r(sales_2050(R, int(round(lc / m)), lh), 1),
                            'commercial_life_scaled_years': int(round(lc / m)), 'demand_twh': r(tot(R, 'Medium'), 1),
                            'commercial_fleet_million': r(fl(R, 'Medium', 'fleet_ind')[i] / 1e6, 1)}
    out['shift_sensitivity_medium_2050'] = shifts
    # implied sales from results/diffusion/summary.json (written by src/diffusion_variants.py, which runs first)
    ds = json.loads((ROOT / 'results' / 'diffusion' / 'summary.json').read_text(encoding='utf-8'))['logistic']
    out['implied_sales'] = {s: {'sales_2050_million': {L: ds[s][f'sales_m_{L}']['2050'] for L in LIVES},
                                'sales_2050_commercial_household_million_central': ds[s]['sales_2050_commercial_household_m_central'],
                                'first_year_above_car_mean': {L: ds[s][f'first_year_sales_above_car_mean_{L}'] for L in LIVES}}
                            for s in SC}
    out['car_market_million_per_year'] = {'mean_2007_2025': r(CAR_MARKET_M, 1), 'min': r(CAR_MIN_M, 1), 'max': r(CAR_MAX_M, 1)}
    # Results: TYNDP 2026 growth 2025-2050 (EU-27) used in the comparisons
    out['tyndp_eu27_growth_2025_2050_twh'] = {k: r(ty[f'{k}_growth_2025'], 0) for k in ('final', 'transport', 'industry', 'buildings')}
    # Results: labour force decline, household saturation, humanoidable share by sector (Fig. 1a bars)
    out['labour_force_decline_2025_2050_pct'] = r(100 * M['LABOUR_GAP_2050'], 1)
    out['household_saturation_pct'] = {s: r(100 * M['RES_SCENARIOS'][s]['L'], 1) for s in SC}
    # Methods and Table 1: household time use, share of it taken over and robot working hours (household-weighted)
    out['household_time_use'] = {k: {kk: r(vv) for kk, vv in v.items()} if isinstance(v, dict)
                                 else [r(x) for x in v] if isinstance(v, list) else r(v)
                                 for k, v in M['HH_TIME_SUMMARY'].items()}
    sp = M['SECTOR_PARAMS']
    out['humanoidable_share_by_sector_pct'] = {x: r(100 * sp[x][1], 1) for x in sorted(sp, key=lambda x: -sp[x][1])}
    man = {c: v for (c, x), v in M['H_BY_COUNTRY'].items() if x == 'Manufacturing'}
    lo, hi = min(man, key=man.get), max(man, key=man.get)
    out['manufacturing_humanoidable_range_pct'] = {lo: r(100 * man[lo], 1), hi: r(100 * man[hi], 1)}
    # Results: global sensitivity analysis (results/gsa/, from src/global_sensitivity.py)
    gs = json.loads((ROOT / 'results' / 'gsa' / 'summary.json').read_text(encoding='utf-8'))
    sob = pd.read_csv(ROOT / 'results' / 'gsa' / 'sobol_medium.csv')
    sob = sob[sob['output'] == 'demand_2050_twh'].set_index('factor')

    def shares(ix):  # first-order (S1) or total (ST) indices of the inputs the manuscript names
        x = sob[ix]
        return {'publication_year_weighting': r(x['recency_base'], 3),
                'europe_shares': r(x['europe_share_ind'] + x['europe_share_hh'], 3),
                'productivity': r(x['theta'], 3),
                'measured_power_states_max': r(max(x[k] for k in ('walk_full_kw', 'drive_svc_kw', 'idle_mult')), 3)}
    out['global_sensitivity'] = {
        'inputs_varied_within_scenarios': gs['inputs'] - 1,
        'sobol_medium_model_runs': gs['sobol_medium']['model_runs'],
        'sum_S1_medium_demand_2050': gs['sobol_medium']['sum_S1']['demand_2050_twh'],
        'sobol_all_inputs_model_runs': gs['sobol_all_inputs']['model_runs'],
        'adoption_ST_demand_2050': gs['sobol_all_inputs']['adoption_ST']['demand_2050_twh'],
        'demand_2050_twh_p5_p95':{s: [gs['monte_carlo'][s]['demand_2050_twh']['5'], gs['monte_carlo'][s]['demand_2050_twh']['95']] for s in SC},
        'S1_medium_demand_2050': shares('S1'),
        'ST_medium_demand_2050': shares('ST')}
    (ROOT / 'results' / 'text_numbers.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(out, indent=1)[:6000])


if __name__ == '__main__':
    main()
