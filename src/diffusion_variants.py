"""Diffusion-curve variants and implied annual robot sales (Supplementary Note 3, Supplementary Fig. 4).

Runs the model with the central logistic curve, a Gompertz curve through the same 2035 and 2050 anchors, and a Bass
curve anchored only in 2035 (imitation coefficient q = 0.3, 0.4, 0.5; 2050 then follows from the curve). For each
variant it writes demand and year-end fleets by scenario and year, and the annual sales the fleets imply (cohort method,
per segment: sales = net additions + units retired from the cohort sold L years earlier).

Service life is the time a robot stays in the European fleet, across owners. Central: 6 years for commercial and
10 years for household robots, the middle of their ranges; weighted by the Medium scenario's 2050 fleets they average
about 8 years, the life assumed for shipment forecasts that state none (Goldman Sachs states 5 years). Band: 5-8 years for commercial robots, which work about
2,800 h a year on average (from the 5 years stated by Goldman Sachs to Morgan Stanley's 8-year replacement cycle), and 8-12
years for household robots, which work about 3.4 h a day and are limited by calendar ageing and obsolescence rather than
wear (between the lives of a vacuum cleaner and an electric car cited by Citi).
The car benchmark is the 2007-2025 mean of new passenger car registrations in the EU, EFTA and UK, with its range.

Outputs: results/diffusion/diffusion_variants.csv, results/diffusion/summary.json
Run from the repository root after run_all.py:  python src/diffusion_variants.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from model_loader import load_model
OUT = ROOT / 'results' / 'diffusion'
SC = ('Low', 'Medium', 'High')
LIVES = {'central': (6, 10), 'long': (8, 12), 'short': (5, 8)}   # (commercial, household) service life, years; central 6/10
# New passenger car registrations, EU + EFTA + UK (ACEA, via best-selling-cars.com, Jan 2026)
CARS = {2007: 15958871, 2008: 14712158, 2009: 14481545, 2010: 13785698, 2011: 13573550, 2012: 12527912,
        2013: 12308215, 2014: 13006451, 2015: 14202024, 2016: 15131719, 2017: 15631687, 2018: 15624486,
        2019: 15805752, 2020: 11961182, 2021: 11774885, 2022: 11286939, 2023: 12847481, 2024: 12963614,
        2025: 13271270}
CAR_MARKET_M = float(np.mean(list(CARS.values()))) / 1e6            # 2007-2025 mean, million per year
CAR_MIN_M, CAR_MAX_M = min(CARS.values()) / 1e6, max(CARS.values()) / 1e6


def load(curve, q=0.4):
    return load_model(DIFFUSION_CURVE=curve, BASS_Q=q)


def sales(fleet, life):
    s = np.zeros_like(fleet)
    s[0] = fleet[0]
    for t in range(1, len(fleet)):
        s[t] = fleet[t] - fleet[t - 1] + (s[t - life] if t >= life else 0.0)
    return s


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, summ = [], {'car_market_million_per_year': {'mean_2007_2025': round(CAR_MARKET_M, 2),
                                                      'min': round(CAR_MIN_M, 2), 'max': round(CAR_MAX_M, 2)},
                      'service_life_years_commercial_household': LIVES}
    for curve, q in (('logistic', None), ('gompertz', None), ('bass', 0.3), ('bass', 0.4), ('bass', 0.5)):
        M = load(curve, q or 0.4)
        res = M['run_model'](); years = M['years']
        lab = curve if q is None else f'bass_q{q}'
        print(f'{lab}: ' + ', '.join(f"{s} 2050 {sum(res[c][s]['ind_twh'][-11] + res[c][s]['res_twh'][-11] for c in res):.1f}" for s in SC))
        for s in SC:
            twh = sum(res[c][s]['ind_twh'] + res[c][s]['res_twh'] for c in res)
            fi = sum(res[c][s]['fleet_ind'] for c in res); fh = sum(res[c][s]['fleet_res'] for c in res)
            fl = fi + fh
            seg = {k: (sales(fi, lc), sales(fh, lh)) for k, (lc, lh) in LIVES.items()}
            sl = {k: c_ + h_ for k, (c_, h_) in seg.items()}
            for k, y in enumerate(years):
                rows.append({'variant': lab, 'scenario': s, 'year': int(y), 'demand_twh': twh[k], 'fleet_commercial_m': fi[k] / 1e6,
                             'fleet_household_m': fh[k] / 1e6, 'fleet_m': fl[k] / 1e6,
                             **{f'sales_m_{L}': sl[L][k] / 1e6 for L in LIVES},
                             **{f'sales_commercial_m_{L}': seg[L][0][k] / 1e6 for L in LIVES},
                             **{f'sales_household_m_{L}': seg[L][1][k] / 1e6 for L in LIVES}})
            m50 = years <= 2050
            d = {'demand_twh': {str(y): round(float(twh[list(years).index(y)]), 2) for y in (2035, 2040, 2045, 2050, 2060)},
                 'fleet_m': {str(y): round(float(fl[list(years).index(y)] / 1e6), 2) for y in (2035, 2040, 2045, 2050)}}
            i50 = list(years).index(2050); m60 = years <= 2060
            for L in LIVES:
                v = sl[L][m50]; k = int(np.argmax(v))
                d[f'sales_peak_to_2050_{L}'] = {'million': round(float(v[k] / 1e6), 1), 'year': int(years[m50][k])}
                d[f'sales_m_{L}'] = {str(y): round(float(sl[L][list(years).index(y)] / 1e6), 1) for y in (2040, 2045, 2048, 2050)}
                d[f'sales_2050_commercial_household_m_{L}'] = [round(float(seg[L][0][i50] / 1e6), 1), round(float(seg[L][1][i50] / 1e6), 1)]
                for nm, thr in (('mean', CAR_MARKET_M), ('max', CAR_MAX_M)):
                    above = years[m60][sl[L][m60] > thr * 1e6]
                    d[f'first_year_sales_above_car_{nm}_{L}'] = int(above[0]) if len(above) else None
            summ.setdefault(lab, {})[s] = d
    pd.DataFrame(rows).to_csv(OUT / 'diffusion_variants.csv', index=False, float_format='%.5g')
    (OUT / 'summary.json').write_text(json.dumps(summ, indent=1), encoding='utf-8')
    print('written', OUT)




def plot():
    """Supplementary figure: demand paths (logistic vs Gompertz) and implied annual sales against the car market."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    fam = 'Arial' if any('Arial' in f.name for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
    plt.rcParams.update({'font.family': fam, 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
                         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.linewidth': 0.6,
                         'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400, 'pdf.fonttype': 42, 'legend.frameon': False,
                         'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e'})
    INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
    SCEN_C = {'Low': '#9fd3c7', 'Medium': '#2c8c7d', 'High': '#134e46'}
    d = pd.read_csv(OUT / 'diffusion_variants.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.09, 2.9), gridspec_kw={'wspace': 0.32})
    for s in SC:
        for v, ls in (('logistic', '-'), ('gompertz', (0, (3, 1.6)))):
            q = d[(d.variant == v) & (d.scenario == s)]
            a.plot(q.year, q.demand_twh, color=SCEN_C[s], lw=1.3 if v == 'logistic' else 1.1, ls=ls)
            qq = q[q.year >= 2030]
            b.plot(qq.year, qq.sales_m_central, color=SCEN_C[s], lw=1.3 if v == 'logistic' else 1.1, ls=ls)
            if v == 'logistic':
                b.fill_between(qq.year, qq.sales_m_long, qq.sales_m_short, color=SCEN_C[s], alpha=0.16, lw=0)
        ql = d[(d.variant == 'logistic') & (d.scenario == s)]
        a.text(2060.6, ql.demand_twh.iloc[-1], s, color=INK, fontsize=6.5, va='center', ha='left')
        qb = ql[ql.year == 2060]
        b.text(2060.6, float(qb.sales_m_central.iloc[0]), s, color=INK, fontsize=6.5, va='center', ha='left')
    for ax in (a, b):
        ax.axvline(2050, color=MUTED, lw=0.6, ls=':')
        ax.grid(axis='y', color=GRID, lw=0.5); ax.set_axisbelow(True)
    a.set_xlim(2025, 2060); a.set_ylim(0, None); a.set_ylabel('Electricity demand, 32 countries (TWh yr$^{-1}$)')
    b.set_xlim(2030, 2060); b.set_ylim(0, None); b.set_ylabel('Robots sold per year (million)')
    b.axhspan(CAR_MIN_M, CAR_MAX_M, color=GRID, alpha=0.7, lw=0, zorder=0)
    b.axhline(CAR_MARKET_M, color=INK2, lw=0.8, ls=(0, (1, 1.5)))
    a.text(2050.5, 6, '2050 anchor', fontsize=6, color=MUTED, va='bottom', ha='left')
    a.set_title('Demand: logistic (central) and Gompertz', loc='left')
    b.set_title('Implied annual sales (6/10-year lives; band: 5–8/8–12)', loc='left')
    h = [Line2D([], [], color=INK2, lw=1.3), Line2D([], [], color=INK2, lw=1.1, ls=(0, (3, 1.6)))]
    from matplotlib.patches import Patch
    hb = h + [Line2D([], [], color=INK2, lw=0.8, ls=(0, (1, 1.5))), Patch(color=GRID, alpha=0.7, lw=0)]
    # one legend below both panels, so it covers no curve or label
    fig.legend(hb, ['Logistic curve (central)', 'Gompertz curve (same anchors)',
                    f'New cars registered in the EU, EFTA and UK, 2007–2025 mean ({CAR_MARKET_M:.1f} million)',
                    f'New cars, 2007–2025 range ({CAR_MIN_M:.1f}–{CAR_MAX_M:.1f} million)'],
               loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=2, columnspacing=2.0, handlelength=2.2)
    for ax, l in ((a, 'a'), (b, 'b')):
        ax.text(-0.13, 1.06, l, transform=ax.transAxes, fontweight='bold', fontsize=8)
    f = ROOT / 'figures' / 'figS_diffusion.png'
    fig.savefig(f, bbox_inches='tight'); fig.savefig(Path(f).with_suffix('.pdf'), bbox_inches='tight'); plt.close(fig)
    print('Figure:', f.relative_to(ROOT))


if __name__ == '__main__':
    if '--plot-only' not in sys.argv:
        main()
    plot()
