"""National and European peak load with humanoid robot charging added to hourly load in 2025.

Adds the 2050 charging load of humanoid robots (results/model/charging_load_2050_by_country.csv, written by
run_all.py; commercial robots on working days (Monday-Friday) and weekends, household robots on an average day,
in local time with daylight saving time) to the hourly
actual total load of 2025 from the ENTSO-E Transparency Platform (results/entsoe_check/hourly_load_2025_utc.csv,
written by src/check_entsoe_peak_2025.py), and reports for each country and for the European aggregate:
  - the highest evening load (17:00-22:00 local time) and the annual peak with and without robots, their date and
    hour, and the increase (MW and % of the 2025 value);
  - the robot load in the hour of the 2025 peak;
  - the steepest three-hour upward ramp with and without robots;
  - robot demand as a share of 2025 consumption, for comparison with the peak increase.
2025 load is the reference because national 2050 load profiles are not published; heat pumps, electric vehicles and
other new loads will change the shape of national load by 2050, so the results show how robot charging falls
relative to today's national peaks, not 2050 adequacy. Countries without Transparency Platform data (Cyprus,
Malta, United Kingdom) are not included.

Usage (from the repository root, after run_all.py and src/check_entsoe_peak_2025.py):
    python src/national_peaks_entsoe.py
Outputs: results/entsoe_check/national_peaks_2050_robots.csv, results/entsoe_check/national_peaks_summary.txt and
figures/figS_national_peaks.png (Supplementary Fig.: European load on the peak day and national peak increases).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LOAD = ROOT / 'results' / 'entsoe_check' / 'hourly_load_2025_utc.csv'
ROBOTS = ROOT / 'results' / 'model' / 'charging_load_2050_by_country.csv'
OUT = ROOT / 'results' / 'entsoe_check'

TZ = {'Austria': 'Europe/Vienna', 'Belgium': 'Europe/Brussels', 'Bulgaria': 'Europe/Sofia', 'Croatia': 'Europe/Zagreb',
      'Cyprus': 'Asia/Nicosia', 'Czechia': 'Europe/Prague', 'Denmark': 'Europe/Copenhagen', 'Estonia': 'Europe/Tallinn',
      'Finland': 'Europe/Helsinki', 'France': 'Europe/Paris', 'Germany': 'Europe/Berlin', 'Greece': 'Europe/Athens',
      'Hungary': 'Europe/Budapest', 'Ireland': 'Europe/Dublin', 'Italy': 'Europe/Rome', 'Latvia': 'Europe/Riga',
      'Lithuania': 'Europe/Vilnius', 'Luxembourg': 'Europe/Luxembourg', 'Malta': 'Europe/Malta',
      'Netherlands': 'Europe/Amsterdam', 'Poland': 'Europe/Warsaw', 'Portugal': 'Europe/Lisbon',
      'Romania': 'Europe/Bucharest', 'Slovakia': 'Europe/Bratislava', 'Slovenia': 'Europe/Ljubljana',
      'Spain': 'Europe/Madrid', 'Sweden': 'Europe/Stockholm', 'Norway': 'Europe/Oslo', 'Serbia': 'Europe/Belgrade',
      'Bosnia and Herzegovina': 'Europe/Sarajevo', 'North Macedonia': 'Europe/Skopje', 'United Kingdom': 'Europe/London'}
EU27 = ['Austria', 'Belgium', 'Bulgaria', 'Croatia', 'Cyprus', 'Czechia', 'Denmark', 'Estonia', 'Finland', 'France',
        'Germany', 'Greece', 'Hungary', 'Ireland', 'Italy', 'Latvia', 'Lithuania', 'Luxembourg', 'Malta', 'Netherlands',
        'Poland', 'Portugal', 'Romania', 'Slovakia', 'Slovenia', 'Spain', 'Sweden']
# household charging rule and charger power, with commercial charging along shifts (as in Fig. 5c)
CASES = [('after_work', 1.0, 'After evening housework, 1 kW'), ('after_work', 2.0, 'After evening housework, 2 kW'),
         ('top_up', 1.0, 'Top-up after each task, 1 kW'), ('bedtime', 1.0, 'At bedtime, 1 kW'),
         ('managed', 1.0, 'Managed (23:00–06:00)'), ('managed_midday', 1.0, 'Managed, midday (10:00–16:00)')]
RAMP_H = 3
REF_HOUR = pd.Timestamp('2025-01-14 18:00', tz='UTC')   # evening reference hour of the main text (ENTSO-E factsheet)
EVENING = (17, 22)        # evening window, local time; for the European totals 16:00-21:00 UTC (17:00-22:00 CET)


def robot_series(prof, idx, country):
    """Local-time daily profile as an hourly series on a UTC index. `prof` is 24 values (every day) or a dict with
    'working' and 'weekend' profiles (Monday-Friday and Saturday-Sunday, local time; public holidays not modelled)."""
    loc = idx.tz_convert(TZ[country])
    if isinstance(prof, dict):
        wd, we = np.asarray(prof['working']), np.asarray(prof['weekend'])
        return pd.Series(np.where(loc.dayofweek < 5, wd[loc.hour], we[loc.hour]), index=idx)
    return pd.Series(np.asarray(prof)[loc.hour], index=idx)


def com_profile(com, c):
    """Working-day and weekend commercial profiles (MW, 24 values) of one country."""
    q = com[com.country == c]
    return {d: q[q.day == d].sort_values('hour_local')['load_mw'].to_numpy() for d in ('working', 'weekend')}


def metrics(load, robots, evening):
    """Annual and evening peaks with and without robots; evening is a boolean mask of the evening hours."""
    base, tot = load, load + robots
    up = lambda x: (x.shift(-RAMP_H) - x).max()
    t0, t1 = base.idxmax(), tot.idxmax()
    e0, e1 = base[evening], tot[evening]
    return {'evening_peak_2025_mw': e0.max(), 'evening_peak_2025_utc': e0.idxmax(),
            'evening_peak_with_robots_mw': e1.max(), 'evening_peak_with_robots_utc': e1.idxmax(),
            'evening_peak_increase_mw': e1.max() - e0.max(), 'evening_peak_increase_pct': 100 * (e1.max() / e0.max() - 1),
            'peak_2025_mw': base.max(), 'peak_2025_utc': t0, 'peak_with_robots_mw': tot.max(), 'peak_with_robots_utc': t1,
            'peak_increase_mw': tot.max() - base.max(), 'peak_increase_pct': 100 * (tot.max() / base.max() - 1),
            'robot_load_at_2025_peak_mw': robots[t0], 'robot_load_max_mw': robots.max(),
            'ramp3h_2025_mw': up(base), 'ramp3h_with_robots_mw': up(tot),
            'robot_share_of_2025_energy_pct': 100 * robots.sum() / base.sum(),
            'load_2025_at_reference_hour_mw': base.get(REF_HOUR, np.nan)}


def main():
    if not LOAD.exists():
        raise SystemExit(f'{LOAD} not found: run src/check_entsoe_peak_2025.py first (needs an ENTSO-E API key).')
    load = pd.read_csv(LOAD, index_col=0)
    load.index = pd.to_datetime(load.index, utc=True)
    load = load.interpolate(limit=3, limit_area='inside')
    rob = pd.read_csv(ROBOTS)
    rows = []
    countries = [c for c in TZ if c in load and load[c].notna().sum() > 0.99 * len(load)]
    groups = {'Europe (study countries with data)': countries, 'EU-27 (with data)': [c for c in countries if c in EU27]}
    for sc in rob['scenario'].unique():
        com = rob[(rob.scenario == sc) & (rob.use == 'commercial') & (rob.rule == 'shift')]
        for rule, kw, lab in CASES:
            hh = rob[(rob.scenario == sc) & (rob.use == 'household') & (rob.rule == rule) & (rob.charger_kw == kw)]
            series = {}
            for c in countries:
                hh_c = hh[hh.country == c].sort_values('hour_local')['load_mw'].to_numpy()
                p = {d: v + hh_c for d, v in com_profile(com, c).items()}
                series[c] = robot_series(p, load.index, c)
                h = load.index.tz_convert(TZ[c]).hour
                rows.append({'area': c, 'scenario': sc, 'case': lab,
                             **metrics(load[c], series[c], (h >= EVENING[0]) & (h < EVENING[1]))})
            for g, cs in groups.items():
                L = load[cs].sum(axis=1, min_count=len(cs)).dropna()
                Rb = pd.DataFrame(series)[cs].sum(axis=1).reindex(L.index)
                h = L.index.hour + 1                                  # CET
                m = metrics(L, Rb, (h >= EVENING[0]) & (h < EVENING[1]))
                m['sum_of_national_increases_mw'] = sum(r['peak_increase_mw'] for r in rows
                                                        if r['scenario'] == sc and r['case'] == lab and r['area'] in cs)
                rows.append({'area': g, 'scenario': sc, 'case': lab, **m})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'national_peaks_2050_robots.csv', index=False, float_format='%.2f')

    lines = []
    def say(x=''):
        print(x); lines.append(x)
    say('Humanoid robot charging in 2050 added to hourly load in 2025 (ENTSO-E Transparency Platform)')
    say(f'{len(countries)} countries with data; commercial robots charge along shifts.')
    for sc in ('Medium',):
        for lab in [c[2] for c in CASES]:
            say(); say(f'{sc}, household charging: {lab}')
            for g in groups:
                r = df[(df.area == g) & (df.scenario == sc) & (df.case == lab)].iloc[0]
                say(f'  {g}: peak {r.peak_2025_mw / 1e3:.1f} GW ({r.peak_2025_utc:%d %b %H:%M} UTC) -> '
                    f'{r.peak_with_robots_mw / 1e3:.1f} GW ({r.peak_with_robots_utc:%d %b %H:%M} UTC): '
                    f'+{r.peak_increase_mw / 1e3:.1f} GW (+{r.peak_increase_pct:.1f}%); robots at the 2025 peak hour '
                    f'{r.robot_load_at_2025_peak_mw / 1e3:.1f} GW; sum of national peak increases '
                    f'{r.sum_of_national_increases_mw / 1e3:.1f} GW; robot energy {r.robot_share_of_2025_energy_pct:.1f}% of 2025 load')
                say(f'    evening peak {r.evening_peak_2025_mw / 1e3:.1f} GW ({r.evening_peak_2025_utc:%d %b %H:%M} UTC) -> '
                    f'+{r.evening_peak_increase_mw / 1e3:.1f} GW (+{r.evening_peak_increase_pct:.1f}%)')
            n = df[(df.scenario == sc) & (df.case == lab) & df.area.isin(countries)].sort_values('evening_peak_increase_pct')
            say('  national evening peak increase: median %.1f%%, range %.1f%% (%s) to %.1f%% (%s)' % (
                n.evening_peak_increase_pct.median(), n.evening_peak_increase_pct.iloc[0], n.area.iloc[0],
                n.evening_peak_increase_pct.iloc[-1], n.area.iloc[-1]))
            n = n.sort_values('peak_increase_pct')
            say('  national annual peak increase: median %.1f%%, range %.1f%% (%s) to %.1f%% (%s)' % (
                n.peak_increase_pct.median(), n.peak_increase_pct.iloc[0], n.area.iloc[0], n.peak_increase_pct.iloc[-1], n.area.iloc[-1]))
            say('  peak increase / robot energy share: median %.2f' % (n.peak_increase_pct / n.robot_share_of_2025_energy_pct).median())
    (OUT / 'national_peaks_summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    plot(df, load, rob, countries)


def plot(df, load, rob, countries, sc='Medium'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fam = 'Arial' if any('Arial' in f.name for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
    plt.rcParams.update({'font.family': fam, 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
                         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.linewidth': 0.6,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400, 'legend.frameon': False, 'pdf.fonttype': 42,
                         'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
    INK, MUTED, GRID, BLUE, ORANGE, AQUA = '#0b0b0b', '#8a8983', '#e4e3df', '#0072b2', '#d55e00', '#cc79a7'
    YELLOW = '#e69f00'                                              # midday window, as in Fig. 5
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 4.6), gridspec_kw={'width_ratios': [1, 1.05], 'wspace': 0.62})
    # a: coincident load of the study countries on the two days around the 2025 peak, with robots added
    day = load.loc['2025-01-13':'2025-01-14', countries].sum(axis=1) / 1e3
    com = rob[(rob.scenario == sc) & (rob.use == 'commercial') & (rob.rule == 'shift')]
    # commercial charging and the draw of household robots on the dock are common to all cases shown, so they are
    # drawn once; each household case is drawn only where household robots charge (plus one hour either side, so the
    # line branches off the common line). Where the cases coincide, a single line shows, instead of overlapping
    # dashes that read as one continuous line.
    dock = rob[(rob.scenario == sc) & (rob.use == 'household') & (rob.rule == 'dock')]
    add_com = sum(robot_series({d: v + dock[dock.country == c].sort_values('hour_local')['load_mw'].to_numpy()
                                for d, v in com_profile(com, c).items()}, day.index, c) for c in countries) / 1e3
    a.plot(day.index, day + add_com, color=BLUE, lw=1.1,
           label='2025 load + commercial robots + household robots on the dock (all cases)', zorder=2)
    for rule, kw, lab, col, ls in (('after_work', 2.0, 'household robots after the evening housework, 2 kW', ORANGE, (0, (3, 1.5))),
                                   ('after_work', 1.0, 'household robots after the evening housework, 1 kW', ORANGE, '-'),
                                   ('managed', 1.0, 'household charging managed, night (23:00–06:00)', AQUA, (0, (5, 1.2, 1.2, 1.2))),   # dash-dot as in Fig. 5
                                   ('managed_midday', 1.0, 'household charging managed, midday (10:00–16:00)', YELLOW, (0, (7, 1.5)))):
        hh = rob[(rob.scenario == sc) & (rob.use == 'household') & (rob.rule == rule) & (rob.charger_kw == kw)]
        add = sum(robot_series({d: v + hh[hh.country == c].sort_values('hour_local')['load_mw'].to_numpy()
                                for d, v in com_profile(com, c).items()}, day.index, c)
                  for c in countries) / 1e3
        hh_on = (add - add_com) > 0.1                                # GW of household charging, beyond the dock
        hh_on = hh_on | hh_on.shift(1, fill_value=False) | hh_on.shift(-1, fill_value=False)
        a.plot(day.index, (day + add).where(hh_on), color=col, lw=1.1, ls=ls, label='2025 load + all robots, ' + lab, zorder=3)
    a.plot(day.index, day, color=INK, lw=1.1, label='2025 load', zorder=4)
    for d0 in ('2025-01-13', '2025-01-14'):                         # evening window, 17:00-22:00 CET
        a.axvspan(pd.Timestamp(f'{d0} 16:00', tz='UTC'), pd.Timestamp(f'{d0} 21:00', tz='UTC'), color='#ecebe7', lw=0, zorder=0)
    for d0 in ('2025-01-13', '2025-01-14'):                         # label at the foot of the band, clear of the curves
        a.text(pd.Timestamp(f'{d0} 18:30', tz='UTC'), 284, 'evening', ha='center', va='bottom', fontsize=6, color=MUTED)
    hh_ = day.index.hour + 1                                        # CET
    a.axhline(day[(hh_ >= EVENING[0]) & (hh_ < EVENING[1])].max(), color=MUTED, lw=0.6, ls=':')   # highest evening load
    a.set_ylim(280, 480); a.set_ylabel('Load of the 29 countries (GW)')
    a.set_xticks(pd.date_range('2025-01-13', periods=9, freq='6h', tz='UTC'))
    a.set_xticklabels(['13 Jan', '06', '12', '18', '14 Jan', '06', '12', '18', ''])
    a.set_xlabel('Hour (UTC)'); a.grid(axis='y', color=GRID, lw=0.5); a.set_axisbelow(True)
    a.set_title(f'{len(countries)} countries, 13–14 January 2025', loc='left')
    h_, l_ = a.get_legend_handles_labels()
    order_ = [len(l_) - 1, 0] + list(range(len(l_) - 2, 0, -1))   # 2025 load, + commercial, then household cases
    a.legend([h_[i] for i in order_], [l_[i] for i in order_], loc='upper center', bbox_to_anchor=(0.5, -0.13), fontsize=6.2)
    a.text(-0.13, 1.04, 'a', transform=a.transAxes, fontweight='bold', fontsize=8)
    # b: increase in the national evening peak by household charging rule
    m = df[(df.scenario == sc) & df.area.isin(countries)]
    get = lambda lab, col='evening_peak_increase_pct': m[m.case == lab].set_index('area')[col]
    man, aw1, aw2 = get('Managed (23:00–06:00)'), get('After evening housework, 1 kW'), get('After evening housework, 2 kW')
    order = aw2.sort_values().index
    y = np.arange(len(order))
    b.barh(y, man[order], color=AQUA, height=0.62, label='Managed household charging (night or midday window)')
    b.scatter(aw1[order], y, color=ORANGE, s=9, zorder=3, label='After the evening housework, 1 kW')
    b.scatter(aw2[order], y, color=ORANGE, marker='|', s=30, lw=1.1, zorder=3, label='After the evening housework, 2 kW')
    b.set_yticks(y); b.set_yticklabels(list(order), fontsize=6)
    b.set_xlabel('Increase in national evening peak load (% of 2025 evening peak)')
    b.grid(axis='x', color=GRID, lw=0.5); b.set_axisbelow(True)
    b.set_ylim(-0.7, len(order) - 0.3)
    b.set_title('Highest evening load (17:00–22:00 local time)', loc='left')
    b.legend(loc='upper center', bbox_to_anchor=(0.45, -0.13), fontsize=6.2)   # below the panel, clear of the bars
    b.text(-0.5, 1.04, 'b', transform=b.transAxes, fontweight='bold', fontsize=8)
    f = ROOT / 'figures' / 'figS_national_peaks.png'
    fig.savefig(f, bbox_inches='tight'); fig.savefig(f.with_suffix('.pdf'), bbox_inches='tight'); plt.close(fig)
    print(f'Figure: {f.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
