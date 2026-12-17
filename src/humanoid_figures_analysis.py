# Figures 1-5 for the manuscript "Electrifying work", generated from the model results.
# Run from the repository root after src/humanoid_model.py (run_all.py does both). It loads the model, reads the
# sensitivity CSV written by the full model run, and saves fig1_work.png ... fig5_charging.png into ./figures.
# Needs data/tyndp/TYNDP2026_ETM_DASHBOARD.xlsx (run_all.py downloads it).
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.abspath('figures'); os.makedirs(HERE, exist_ok=True)
RUN = os.path.abspath('.')
sys.path.insert(0, os.path.join(RUN, 'src'))
from model_loader import load_model
import household_charging as HCH

M = load_model()
years, R, SC = M['years'], M['results'], list(M['scenarios'])
i50 = M['idx_2050']
sens = pd.read_csv(f"{RUN}/results/model/sensitivity_tornado_2050_TWh.csv")

# ---------- style
_fam = 'Arial' if any('Arial' in f.name for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
plt.rcParams.update({'font.family': _fam, 'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
                     'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 400, 'pdf.fonttype': 42,
                     'axes.edgecolor': '#52514e', 'xtick.color': '#52514e', 'ytick.color': '#52514e',
                     'axes.labelcolor': '#0b0b0b', 'text.color': '#0b0b0b', 'legend.frameon': False,
                     'mathtext.fontset': 'custom', 'mathtext.rm': _fam, 'mathtext.it': _fam + ':italic', 'mathtext.default': 'regular'})
INK, INK2, MUTED, GRID = '#0b0b0b', '#52514e', '#8a8983', '#e4e3df'
BLUE, ORANGE, AQUA, YELLOW, RED = '#0072b2', '#d55e00', '#cc79a7', '#e69f00', '#d55e00'
SCEN_C = {'Low': '#9fd3c7', 'Medium': '#2c8c7d', 'High': '#134e46'}   # ordinal teal ramp (Okabe-Ito accents, teal scenarios)
GRAYBAR = '#b9b7b0'
W2 = 7.09   # 180 mm

def letter(ax, s, x=-0.12, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='left')

def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, lw=0.5); ax.set_axisbelow(True)

# =====================================================================================
# Fig. 2  Power of humanoid platforms by mass, and daily energy per robot (class-based power model)
# Platform values: data/power/platform_power.csv (measured, disclosed, battery capacity / runtime, earlier
# platforms). Battery-side values are converted to the grid with the central charging efficiency.
# =====================================================================================
P = M['BASE_PARAMS']
fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 3.9), gridspec_kw={'width_ratios': [2.0, 1]})
pp = pd.read_csv(f'{RUN}/data/power/platform_power.csv')
pp['kw'] = np.where(pp['power_kw'].notna(), pp['power_kw'], pp['battery_kwh'] / pp['runtime_h'])
pp['grid_kw'] = np.where(pp['side'] == 'battery', pp['kw'] / P['charge_eff'], pp['kw'])
pp['w_per_kg'] = 1000 * pp['grid_kw'] / pp['mass_kg']
# Fig. 2a shows current platforms with measured values or values from battery capacity and runtime. Older platforms
# (Honda ASIMO, 2000; Agility Cassie, 2017), the Tesla Optimus prototype values (AI Day 2022 livestream, a weak
# source) and an analyst estimate for Optimus V2 are in data/power/platform_power.csv but are not shown; none of
# them enters the model.
FIG2_SKIP = {('Honda ASIMO', 'typical'), ('Honda ASIMO (running)', 'running'), ('Agility Cassie (legs only)', 'walking'),
             ('Tesla Optimus (prototype)', 'walking'), ('Tesla Optimus (prototype)', 'seated'), ('Tesla Optimus V2', 'dynamic')}
pq = pp[[(pl, st) not in FIG2_SKIP for pl, st in zip(pp['platform'], pp['state'])]]
YTOP = 1.0
# iso-lines of power per mass, labelled where they leave the plot
xs = np.array([24, 215])
for wkg in (5, 10, 20):
    a.plot(xs, xs * wkg / 1000, color=GRID, lw=0.7, ls=(0, (3, 2)), zorder=0)
    xe = 212 if wkg * 212 / 1000 < YTOP else YTOP / wkg * 1000 * 0.97
    a.text(xe, xe * wkg / 1000 * 1.05, f'{wkg:g} W kg$^{{-1}}$', fontsize=5.3, color=MUTED, ha='right', va='bottom')
GROUP = {'measured': (BLUE, 'o', 'Measured, Fraunhofer IPA (2026)'), 'runtime': (ORANGE, 's', 'Battery capacity and runtime')}
OPEN = ('standing', 'seated')
seen = set()
for _, r in pq.iterrows():
    c, m, name = GROUP[r['group']]
    op = r['state'] in OPEN
    a.plot(r['mass_kg'], r['grid_kw'], m, ms=4.4, mfc='white' if op else c, mec=c,
           mew=0.9 if op else 0.5, ls='none', label=None if r['group'] in seen else name, zorder=3)
    seen.add(r['group'])
# pairs (moving vs standing / seated) joined by a thin line
for plat in pq['platform'].unique():
    q = pq[(pq['platform'] == plat) & pq['state'].isin(['walking', 'driving', 'standing', 'seated'])]
    if len(q) == 2:
        a.plot(q['mass_kg'], q['grid_kw'], color=GROUP[q['group'].iloc[0]][0], lw=0.6, zorder=2, ls='-')
# one label per platform; runtime values of measured platforms (orange squares on the G1 and G2 lines) are labelled
# with the rated runtime
LBL = {  # platform/state -> (label, dx points, dy points, ha)
    ('Unitree G1', 'standing'): ('G1', 5, 0, 'left'), ('Unitree G1', 'typical'): ('2 h runtime', 4, -6, 'left'),
    ('Dobot Atom Max', 'walking'): ('Dobot', 5, 2, 'left'),
    ('Figure 03', 'typical'): ('Figure 02, 03', 5, -8, 'center'),
    ('1X NEO', 'typical'): ('NEO', -4, 4, 'right'), ('Unitree H2', 'typical'): ('H2', 5, 0, 'left'),
    ('UBTECH Walker X', 'typical'): ('Walker X', 5, -1, 'left'),
    ('PAL TALOS', 'walking'): ('TALOS', 5, 0, 'left'), ('PAL TALOS', 'standing'): ('standby', 5, 0, 'left'),   # TALOS value is its standby, spelt as in the text
    ('AgiBot G2 (wheeled)', 'driving'): ('AgiBot G2', -5, 2, 'right'),
    ('AgiBot G2 (wheeled)', 'typical'): ('4 h runtime', -5, 0, 'right'),
    ('Neura MiPa (wheeled)', 'driving'): ('MiPa', 5, 0, 'left'),
}
for _, r in pq.iterrows():
    lab, dx, dy, ha = LBL.get((r['platform'], r['state']), (None, 0, 0, 'left'))
    if lab:
        a.annotate(lab, (r['mass_kg'], r['grid_kw']), xytext=(dx, dy), textcoords='offset points', fontsize=5.5,
                   color=INK2, ha=ha, va='center')
# values used in this study: work power of each class across sector activity mixes (grid side)
_eta = M['CLASS_MEASURED_ETA']
def _class_work(cl):
    v = [M['mix_power'](M['ACTIVITY'].loc[s_], {cl: 1.0}, P)[0] / _eta for s_ in M['ACTIVITY'].index]
    return min(v), max(v)
BAND = {'legged_light': (30, 40, 'light legged', 'above'), 'wheeled_svc': (42, 50, 'wheeled\nservice', 'above'),
        'legged_full': (58, 73, 'full-size legged', 'above'), 'wheeled_ind': (165, 205, 'wheeled\nindustrial', 'above')}
for cl, (x0, x1, lab, pos) in BAND.items():
    lo_, hi_ = _class_work(cl)
    a.fill_between([x0, x1], [lo_, lo_], [hi_, hi_], facecolor='#dedcd6', edgecolor=INK2, lw=0.5, zorder=1,
                   label='Work power in this study, by class' if cl == 'legged_full' else None)
    xm = np.sqrt(x0 * x1)
    a.annotate(lab, (xm, hi_ if pos == 'above' else lo_), xytext=(0, 3 if pos == 'above' else -3), textcoords='offset points',
               fontsize=5.5, color=INK, ha='center', va='bottom' if pos == 'above' else 'top', style='italic',
               linespacing=0.9, zorder=5, bbox=dict(boxstyle='square,pad=0.05', fc='white', ec='none'))
a.set_xscale('log'); a.set_yscale('log')
a.set_xlim(24, 215); a.set_ylim(0.1, YTOP)
# 1-2-5 major ticks (plus 30, where the axis starts) and unlabelled minor ticks, as usual on log axes
a.set_xticks([30, 50, 100, 200]); a.set_xticklabels(['30', '50', '100', '200'])
a.set_xticks([40, 60, 70, 80, 90, 150], minor=True); a.set_xticklabels([], minor=True)
a.set_yticks([0.1, 0.2, 0.5, 1]); a.set_yticklabels(['0.1', '0.2', '0.5', '1'])
a.set_yticks([0.3, 0.4, 0.6, 0.7, 0.8, 0.9], minor=True); a.set_yticklabels([], minor=True)
a.tick_params(which='minor', length=1.5, width=0.5)
a.set_xlabel('Robot mass (kg)'); a.set_ylabel('Average power at the grid (kW)')
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
_mk = lambda c_, m_, ms_, filled: Line2D([], [], marker=m_, ls='none', ms=ms_, mfc=c_ if filled else 'white', mec=c_,
                                      mew=0.5 if filled else 0.9)
h_ = [_mk(BLUE, 'o', 4.4, True), _mk(BLUE, 'o', 4.4, False), _mk(ORANGE, 's', 4.4, True),
      Patch(facecolor='#dedcd6', edgecolor=INK2, lw=0.5)]
l_ = ['Measured, Fraunhofer IPA (2026): walking or driving', 'Measured, Fraunhofer IPA (2026): standing',
      'Battery capacity and runtime', 'Work power in this study, by class']
a.legend(h_, l_, loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2, handletextpad=0.5, fontsize=6,
         columnspacing=1.2)
letter(a, 'a', x=-0.09)

# daily energy per robot by state (class model)
ah = M['df_merged_valid'].groupby('Economic Sector (NACE Rev. 2)')['Avg Weekly Hours'].mean() * M['WEEKS_WORKED']
def daily_sector(sector, shifts):
    w, wt, ws, idl = M['sector_power'](sector, P)
    act = shifts * ah[sector] / 365; wait = ws * act; non = 24 - act - wait
    ih = min(P['idle_work_share'] * act, non)                 # idle-ready during operating hours
    r = M['com_ready'](sector, P)                             # share ready outside operating hours (care), rest off
    ready = ih * idl + r * (non - ih) * M['ready_power'](idl, P)
    off = (1 - r) * (non - ih) * P['off_kw']
    e = [act * w, wait * wt, ready, off]
    return e + [sum(e) / P['charge_eff'] - sum(e)]
bal = {
    'Heavy\nindustry\n(2 shifts)': daily_sector('Manufacturing', 2.0),
    'Services\n(1.5 shifts)': daily_sector('Wholesale and retail trade; repair of motor vehicles and motorcycles', 1.5),
    'Offices\n(1 shift)': daily_sector('Public administration and defence; compulsory social security', 1.0),
}
_w = M['latest_per_geo'].set_index('geo')['households']
hh_h = sum(M['hh_active_hours'](g, P)[i50] * _w[g] for g in M['valid_countries']) / sum(_w[g] for g in M['valid_countries'])
hw, hwt, hws, hid = M['hh_power'](P)
_ih, _pi, _oh, _po = M['hh_nonwork'](P, hh_h)
_pr = M['ready_power'](hid, P)            # households that keep the robot ready count as ready, not off
_e = [hh_h * hw, hws * hh_h * hwt, _ih * _pi + _oh * P['hh_care_ready'] * _pr, _oh * (1 - P['hh_care_ready']) * P['off_kw']]
bal['Household\n(2050 mean)'] = _e + [sum(_e) / P['charge_eff'] - sum(_e)]
FIG2B_HOURS = {'household_active_h': round(float(hh_h), 2), 'household_ready_h_incl_idle': round(float(_ih), 2),
               'household_off_h': round(float(_oh), 2)}
print('Fig. 2b components (kWh/d: work, waiting, idle, off, losses):', {k.replace(chr(10), ' '): [round(float(v_), 3) for v_ in vals] for k, vals in bal.items()})
comp = [('Work', BLUE), ('Waiting between tasks', '#56b4e9'), ('Idle mode', ORANGE),
        ('Switched off', AQUA), ('Charging losses', '#a9a7a0')]
x = np.arange(len(bal)); bottom = np.zeros(len(bal))
for j, (name, c) in enumerate(comp):
    v = np.array([bal[k][j] for k in bal])
    b.bar(x, v, 0.62, bottom=bottom, color=c, edgecolor='white', lw=0.3, label=name)   # thin white separators
    bottom += v
for xi, t in zip(x, bottom):
    b.text(xi, t + 0.12, f'{t:.1f}', ha='center', va='bottom', fontsize=6.5, color=INK)
b.set_xticks(x); b.set_xticklabels(list(bal), fontsize=6); b.set_ylabel('Grid electricity per robot (kWh d$^{-1}$)')
b.set_ylim(0, bottom.max() * 1.22); grid(b)
b.legend(loc='upper right', ncol=1, handlelength=1, handleheight=0.8)
letter(b, 'b', x=-0.28)
fig.tight_layout(w_pad=1.5)
fig.savefig(f'{HERE}/fig2_power.png'); fig.savefig(f'{HERE}/fig2_power.pdf'); plt.close(fig)
pp.round(3).to_csv(f'{RUN}/results/platform_power_per_kg.csv', index=False)
FIG1 = {k.replace('\n', ' '): round(sum(v), 2) for k, v in bal.items()}

# =====================================================================================
# Fig. 2  Market forecasts expressed as European work and households; humanoidable shares
# =====================================================================================
rt = M['report_table'].copy()
short = {'Citi GPS (Dec 2024)': 'Citi (2024)', 'Morgan Stanley (Apr 2025)': 'Morgan Stanley (2025)', 'UBS (2025)': 'UBS (2025)',
         'Roland Berger (2026) baseline': 'Roland Berger, baseline (2026)', 'Roland Berger (2026) optimistic': 'Roland Berger, optimistic (2026)',
         'BofA (Mar 2026)': 'Bank of America (2026)'}
rt['label'] = rt['report'].map(short)
emp = M['emp_total_modelled']
hw = sum(np.nan_to_num(r['Employed Persons']) * M['_H'](r['Country'], r['Economic Sector (NACE Rev. 2)'])
         for _, r in M['emp_rows'].iterrows()) / emp
reach = M['_worker_eq_share'](10.0, 'High')
fig = plt.figure(figsize=(W2, 5.5))
gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.95, wspace=0.75)
for k, (col, ttl, key, extra) in enumerate([
        ('ind_share_of_employment', 'Employment performed by robots, 2050 (%)', 'ind_share', True),
        ('hh_share_of_households', 'Households with a robot, 2050 (%)', 'hh_share', False)]):
    ax = fig.add_subplot(gs[1, k]); d = rt.sort_values(col)
    yy = np.arange(len(d))
    ax.hlines(yy, 0, 100 * d[col], color=GRID, lw=1)
    ax.plot(100 * d[col], yy, 'o', color=INK2, ms=4.5, mec='white', mew=0.6, zorder=3)
    for sc in SC:
        v = 100 * M['TARGETS'][sc][key]
        lab = f'{sc}\n{v:.1f}%'
        if extra and sc == 'High' and reach < M['TARGETS'][sc][key]:   # High workplace target capped (Methods)
            lab = f'{sc} {100 * reach:.1f}%\n(target {v:.1f}%)'; v = 100 * reach
        ha = 'left' if lab.endswith('%)') else {'Low': 'left', 'Medium': 'center', 'High': 'right'}[sc]
        ax.axvline(v, color=SCEN_C[sc], lw=1.4, zorder=2, ymax=0.84)
        ax.text(v, len(d) - 0.2, lab, color=INK, fontsize=5.8, ha=ha, va='bottom')
    if extra:
        ax.axvline(100 * hw, color=INK2, lw=0.8, ls=(0, (3, 2)), ymax=0.84)
        ax.text(100 * hw + 0.7, -0.75, f'Humanoidable share {100*hw:.1f}%', fontsize=5.3, color=INK2,
                rotation=90, ha='left', va='bottom')
    ax.set_yticks(yy); ax.set_yticklabels(d['label']); ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 50); ax.set_ylim(-0.8, len(d) + 1.1); ax.set_xlabel(ttl); grid(ax, 'x')
    letter(ax, 'bc'[k], x=-0.62)
# c: humanoidable share by sector across countries
ax = fig.add_subplot(gs[0, :])
sec_short = {'Agriculture, forestry and fishing': 'Agriculture', 'Mining and quarrying': 'Mining', 'Manufacturing': 'Manufacturing',
             'Electricity, gas, steam and air conditioning supply': 'Energy supply',
             'Water supply; sewerage, waste management and remediation activities': 'Water & waste', 'Construction': 'Construction',
             'Transportation and storage': 'Transport & storage', 'Wholesale and retail trade; repair of motor vehicles and motorcycles': 'Trade',
             'Accommodation and food service activities': 'Accommodation & food', 'Administrative and support service activities': 'Administrative services',
             'Human health and social work activities': 'Health & social work', 'Arts, entertainment and recreation': 'Arts & recreation',
             'Other service activities': 'Other services', 'Information and communication': 'Information & communication', 'Financial and insurance activities': 'Finance',
             'Real estate activities': 'Real estate', 'Professional, scientific and technical activities': 'Professional services',
             'Public administration and defence; compulsory social security': 'Public administration', 'Education': 'Education',
             'Activities of extraterritorial organisations and bodies': 'Extraterritorial'}
wave_c = {'early': BLUE, 'mid': ORANGE, 'late': AQUA}
sp = M['SECTOR_PARAMS']
order = sorted([s for s in sp if s != 'Activities of extraterritorial organisations and bodies'], key=lambda s: -sp[s][1])
rng = np.random.default_rng(1)
for i, s in enumerate(order):
    vals = [v for (c, sec), v in M['H_BY_COUNTRY'].items() if sec == s]
    ax.plot(i + rng.uniform(-0.18, 0.18, len(vals)), 100 * np.array(vals), 'o', ms=2.2, color=wave_c[sp[s][0]], alpha=0.55, mew=0)
    ax.plot([i - 0.3, i + 0.3], [100 * sp[s][1]] * 2, color=INK, lw=1.4)
ax.set_xticks(range(len(order))); ax.set_xticklabels([sec_short[s] for s in order], rotation=40, ha='right')
ax.set_ylabel('Humanoidable share of employment (%)'); ax.set_ylim(0, 80); grid(ax)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=wave_c[w], ms=3.5, label=f"{ {'early': 'Early', 'mid': 'Middle', 'late': 'Late'}[w]} adoption wave") for w in wave_c]
          + [Line2D([], [], color=INK, lw=1.4, label='European average')], loc='upper right', ncol=4)
letter(ax, 'a', x=-0.06)
fig.savefig(f'{HERE}/fig1_work.png', bbox_inches='tight'); fig.savefig(f'{HERE}/fig1_work.pdf', bbox_inches='tight'); plt.close(fig)

# =====================================================================================
# Fig. 3  Trajectories, comparison with other new loads, countries
# =====================================================================================
fig = plt.figure(figsize=(W2, 5.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.45, wspace=0.74, width_ratios=[1, 1.2])
a = fig.add_subplot(gs[0, 0]); a.set_title('32 countries (EU-27, UK, NO, RS, BA, MK)', loc='left', fontsize=6.8, pad=8)
# solid to 2050 (calibration year), dotted 2050-2060 (adoption curves continuing towards their ceilings)
solid, dotted = years <= 2050, years >= 2050
A_VALS = {}
# Monte Carlo ranges within each scenario (global sensitivity analysis, results/gsa/monte_carlo_paths.csv): 5th-95th
# percentile (FIG3A_BANDS 'p5p95') or also the 25th-75th percentile ('both'); faded after 2050 like the lines
FIG3A_BANDS = os.environ.get('FIG3A_BANDS', 'p5p95')
_mcp = f'{RUN}/results/gsa/monte_carlo_paths.csv'
MCP = pd.read_csv(_mcp) if os.path.exists(_mcp) and FIG3A_BANDS != 'none' else None
_band_top = 0
if MCP is not None:
    for sc in SC:
        d_ = MCP[MCP.scenario == sc]
        _al = {'Low': 0.30, 'Medium': 0.19, 'High': 0.15}[sc]      # similar visual weight for light and dark blues
        for lo, hi, al in (((('p5', 'p95', _al),) + ((('p25', 'p75', _al * 1.3),) if FIG3A_BANDS == 'both' else ()))):
            m1, m2 = d_.year <= 2050, d_.year >= 2050
            a.fill_between(d_.year[m1], d_[lo][m1], d_[hi][m1], color=SCEN_C[sc], alpha=al, lw=0, zorder=1)
            a.fill_between(d_.year[m2], d_[lo][m2], d_[hi][m2], color=SCEN_C[sc], alpha=al * 0.45, lw=0, zorder=1)
        _band_top = max(_band_top, float(d_.p95.max()))
for sc in SC:
    tw = sum(R[c][sc]['ind_twh'] + R[c][sc]['res_twh'] for c in R)
    v50, v60 = tw[years == 2050][0], tw[years == 2060][0]
    A_VALS[sc] = (round(v50), round(v60))
    a.plot(years[solid], tw[solid], color=SCEN_C[sc], lw=1.8, label=sc)
    a.plot(years[dotted], tw[dotted], color=SCEN_C[sc], lw=1.8, ls=(0, (1.2, 1.2)), dash_capstyle='round')
    a.plot([2050], [v50], 'o', ms=3.2, color=SCEN_C[sc], zorder=4)
    a.text(2049.3, v50 + 6, f'{v50:.0f}', ha='right', va='bottom', fontsize=6.2, color=INK)   # dark ink for contrast
    a.text(2060.6, v60, f'{v60:.0f}', ha='left', va='center', fontsize=6.2, color=INK)
a.axvline(2050, color=MUTED, lw=0.6, zorder=0)
_top = max(max(v[1] for v in A_VALS.values()), _band_top / 1.08)
a.set_xlim(2025, 2060); a.set_ylim(0, 50 * np.ceil(_top * 1.08 / 50))
a.set_ylabel('Humanoid electricity demand (TWh yr$^{-1}$)')
a.set_xticks([2025, 2030, 2035, 2040, 2045, 2050, 2055, 2060]); grid(a)
h_, l_ = a.get_legend_handles_labels(); h_, l_ = h_[::-1], l_[::-1]
if MCP is not None:
    from matplotlib.patches import Patch
    h_ = h_ + [Patch(facecolor=MUTED, alpha=0.3, lw=0)]; l_ = l_ + ['5th–95th percentile']
a.legend(h_, l_, loc='upper left', handlelength=1.5); letter(a, 'a', x=-0.26)
# b: growth 2025-2050 (first year of humanoid deployment) compared with TYNDP 2026 (EU27; 2025 interpolated between
# the 2023 and 2030 values). The TYNDP is the
# only 2050 data-centre benchmark (growth counted from the IEA's 2025 value for Europe, DC0).
b = fig.add_subplot(gs[0, 1]); b.set_title('EU-27', loc='left', fontsize=6.8, pad=8)
T = M['TYNDP26']
EU = M['EU27']
DC0 = M['IEA_DC_EUROPE'][M['BASE_YEAR']]
# TYNDP whiskers: TYNDP 2026 runs its high and low economic variants (HEV, LEV) only to 2040, where they lie a
# fixed percentage below and above National Trends (EU27 final electricity, ETM dashboard; the percentages are
# nearly the same in 2035 and 2040, and exactly 7.5% for data centres). Each variant's 2040 percentage difference
# is applied to the National Trends 2050 value, i.e. the variants keep their relative distance after 2040.
ETM_RAW = pd.read_excel(f'{RUN}/data/tyndp/TYNDP2026_ETM_DASHBOARD.xlsx', sheet_name='data')
_tel = ETM_RAW[(ETM_RAW['ENERGY_CARRIER'] == 'Electricity') & (ETM_RAW['FEC_boolean'] == 'FEC')
               & (ETM_RAW['country_description'] == 'EU')]
def _ty_gap(sel):
    """(LEV, HEV) difference from National Trends in 2050 (TWh): 2040 percentage difference x NT 2050 value."""
    v = _tel[sel(_tel)].groupby(['SCENARIO', 'YEAR'])['values'].sum()
    return tuple((v[(sc_, 2040)] / v[('NT', 2040)] - 1) * v[('NT', 2050)] for sc_ in ('LEV', 'HEV'))
TY_GAP = {'Transport': _ty_gap(lambda d: d['SECTOR'] == 'Transport'),
          'Industry': _ty_gap(lambda d: d['SECTOR'] == 'Industry'),
          'Data centres': _ty_gap(lambda d: d['CATEGORY'] == 'Datacenters & ICT')}
_rng = lambda g, k: (g + TY_GAP[k][0], g + TY_GAP[k][1])
print('Fig. 3b, TYNDP economic variants, 2050 difference from National Trends (TWh): '
      + ', '.join(f'{k} {lo:+.0f}/{hi:+.0f}' for k, (lo, hi) in TY_GAP.items()))
# data centres inside the TYNDP buildings sector: sub-sector 'Datacenters & ICT' (EU27, National Trends; the
# dashboard starts in 2030, so growth is counted from the IEA's 2025 value for Europe, 72 TWh)
_dc = ETM_RAW[(ETM_RAW['ENERGY_CARRIER'] == 'Electricity') & (ETM_RAW['FEC_boolean'] == 'FEC')
             & (ETM_RAW['country_description'] == 'EU') & (ETM_RAW['CATEGORY'] == 'Datacenters & ICT')]
TY_DC = _dc.groupby(['SCENARIO', 'YEAR'])['values'].sum()
TY_DC_GROWTH = TY_DC[('NT', 2050)] - DC0
print('Fig. 3b, TYNDP 2026 data centres (EU27, NT): %s TWh; growth 2025-2050 %.0f of buildings %.0f TWh; 2040 LEV/HEV %.0f/%.0f'
      % ({y: round(TY_DC[('NT', y)]) for y in (2030, 2035, 2040, 2050)}, TY_DC_GROWTH, T['buildings_growth_2025'],
         TY_DC[('LEV', 2040)], TY_DC[('HEV', 2040)]))
rows_b = [('Transport', [(T['pev_growth_2025'], '#8f8d86', 'passenger EVs'), (T['transport_growth_2025'] - T['pev_growth_2025'], GRAYBAR, None)],
           _rng(T['transport_growth_2025'], 'Transport')),
          ('Industry', [(T['industry_growth_2025'], GRAYBAR, None)], _rng(T['industry_growth_2025'], 'Industry')),
          # buildings other than data centres stay roughly flat in TYNDP (heating and cooling up, appliances down),
          # so the buildings row is replaced by its data-centre sub-sector
          ('Data centres', [(TY_DC_GROWTH, GRAYBAR, None)], _rng(TY_DC_GROWTH, 'Data centres'))]
assert abs(TY_DC[('NT', 2050)] - T['dc_2050']) < 0.1, 'TYNDP data-centre value in the model differs from the dashboard'
yb = np.arange(len(rows_b) + 3)[::-1]
for yy, (lab, segs, rng_) in zip(yb, rows_b):
    left = 0
    for v, col, txt in segs:
        b.barh(yy, v, 0.6, left=left, color=col, edgecolor='white')
        if txt: b.text(left + v / 2, yy, txt, ha='center', va='center', fontsize=5.6, color='white')
        left += v
    if rng_:
        b.plot(rng_, [yy, yy], color=INK2, lw=0.9); b.plot(rng_, [yy, yy], '|', color=INK2, ms=4)
    b.text(max(left, rng_[1] if rng_ else 0) + 20, yy, f'{left:,.0f}', va='center', fontsize=6)
# humanoid whiskers: 5th-95th percentile of EU-27 demand in 2050 when all inputs except adoption vary (global
# sensitivity analysis, results/gsa/monte_carlo_<scenario>.csv, column demand_2050_eu27_twh)
MC_EU27 = {}
for sc in SC:
    f_ = f'{RUN}/results/gsa/monte_carlo_{sc.lower()}.csv'
    if os.path.exists(f_):
        _m = pd.read_csv(f_)
        if 'demand_2050_eu27_twh' in _m:
            MC_EU27[sc] = tuple(np.percentile(_m['demand_2050_eu27_twh'], [5, 50, 95]))
for yy, sc in zip(yb[len(rows_b):], SC):
    i25 = int(np.where(years == M['BASE_YEAR'])[0][0])
    ind = sum(R[c][sc]['ind_twh'][i50] - R[c][sc]['ind_twh'][i25] for c in EU)
    res = sum(R[c][sc]['res_twh'][i50] - R[c][sc]['res_twh'][i25] for c in EU)
    h25 = sum(R[c][sc]['ind_twh'][i25] + R[c][sc]['res_twh'][i25] for c in EU)   # 2025 level (whiskers are 2050 levels)
    b.barh(yy, ind, 0.6, color=BLUE, edgecolor='white', label='Humanoids, commercial' if sc == 'Low' else None)
    b.barh(yy, res, 0.6, left=ind, color=ORANGE, edgecolor='white', label='Humanoids, household' if sc == 'Low' else None)
    xr = ind + res
    if sc in MC_EU27:
        lo_w, _, hi_w = MC_EU27[sc]; lo_w, hi_w = lo_w - h25, hi_w - h25
        b.plot([lo_w, hi_w], [yy, yy], color=INK2, lw=0.9); b.plot([lo_w, hi_w], [yy, yy], '|', color=INK2, ms=4)
        xr = max(xr, hi_w)
    b.text(xr + 20, yy, f'{ind + res:,.0f}', va='center', fontsize=6)
b.set_yticks(yb); b.set_yticklabels([r[0] for r in rows_b] + [f'Humanoids, {s}' for s in SC]); b.tick_params(axis='y', length=0)
b.set_xlim(0, 1100); b.set_xlabel('Growth in electricity demand, 2025–2050 (TWh yr$^{-1}$)'); grid(b, 'x')
b.legend(loc='lower right', handlelength=1)
letter(b, 'b', x=-0.5)
# c: countries, growth 2025-2050 as % of current national demand, against TYNDP 2026 national data
_sg = gs[1, :].subgridspec(1, 2, width_ratios=[2.35, 1], wspace=0.62)
c = fig.add_subplot(_sg[0, 0]); c.set_title('EU-27 aggregate and all 32 countries (non-EU countries in grey)', loc='left', fontsize=6.8, pad=8)
el = M['electricity_twh_dict']
iso = {'Austria': 'AT', 'Belgium': 'BE', 'Bulgaria': 'BG', 'Croatia': 'HR', 'Cyprus': 'CY', 'Czechia': 'CZ', 'Denmark': 'DK',
       'Estonia': 'EE', 'Finland': 'FI', 'France': 'FR', 'Germany': 'DE', 'Greece': 'EL', 'Hungary': 'HU', 'Ireland': 'IE',
       'Italy': 'IT', 'Latvia': 'LV', 'Lithuania': 'LT', 'Luxembourg': 'LU', 'Malta': 'MT', 'Netherlands': 'NL', 'Poland': 'PL',
       'Portugal': 'PT', 'Romania': 'RO', 'Slovakia': 'SK', 'Slovenia': 'SI', 'Spain': 'ES', 'Sweden': 'SE', 'United Kingdom': 'UK',
       'Norway': 'NO', 'Serbia': 'RS', 'Bosnia and Herzegovina': 'BA', 'North Macedonia': 'MK'}
# TYNDP 2026 ETM dashboard (National Trends; electricity is unchanged by the NT+ gap-filling), growth 2025 -> 2050.
# The dashboard starts in 2030: country totals in 2025 are interpolated at a constant growth rate between Eurostat 2024
# (the 'current demand' below) and TYNDP 2030; road transport in 2025 is the EU-27 estimate ROAD_EU_2025 split in
# proportion to each country's TYNDP 2030 road demand (EVs used about 1% of European electricity in 2024, IEA GEVO 2025).
ROAD_EU_2025 = 30.0
etm = ETM_RAW.copy()
etm = etm[(etm['ENERGY_CARRIER'] == 'Electricity') & (etm['SCENARIO'] == 'NT')
          & (etm['FEC_boolean'] == 'FEC')].copy()   # final electricity only (drops refineries, international shipping)
etm['YEAR'] = etm['YEAR'].astype(int)
road = etm['SECTOR'].eq('Transport') & etm['SUBSECTOR'].isin(['Cars', 'Vans', 'Trucks', 'Busses'])
iso_ty = {v: ('GR' if v == 'EL' else v) for v in iso.values()}
_el_ty = {iso_ty[iso[k]]: el[k] for k in iso}                       # Eurostat 2024 by TYNDP country code
_g = etm.groupby(['COUNTRY', 'YEAR'])['values'].sum().unstack()
_b24 = pd.Series({c_: _el_ty.get(c_, np.nan) for c_ in _g.index})
TY_TOT = _g[2050] - _b24 * (_g[2030] / _b24) ** ((2025 - 2024) / 6)
_r = etm[road].groupby(['COUNTRY', 'YEAR'])['values'].sum().unstack()
_eu_ty = [iso_ty[iso[k]] for k in M['EU27'] if k in iso]
TY_ROAD = _r[2050] - ROAD_EU_2025 * _r[2030] / _r[2030].reindex(_eu_ty).sum()
TY_EXCL = {'LV'}   # submitted values identical in every year
# Data centres (TYNDP 2026 sub-sector 'Datacenters & ICT', electricity, National Trends) replace road transport
# in Fig. 3c. The dashboard starts in 2030, so 2025 is the IEA's 2025 value for Europe (DC0, 72 TWh; used for the EU-27
# as in Fig. 3b) split in proportion to each country's TYNDP 2030 value, as for road transport. The split runs over all
# EU-27 countries, so the EU-27 growth equals Fig. 3b (2050 value minus 72 TWh).
# Ireland's TYNDP 2030 value (2.0 TWh) is a fifth of its 2035 value (9.9 TWh) and below the
# 7.66 TWh its data centres used in 2025 (CSO, Data Centres Metered Electricity Consumption 2025, July 2026), so the
# split would give it 0.65 TWh. Ireland starts from the measured value instead, and the rest of the 72 TWh is split
# among the other EU-27 countries.
IE_DC_2025 = 7.663
_dcy = etm[etm['CATEGORY'].eq('Datacenters & ICT')].groupby(['COUNTRY', 'YEAR'])['values'].sum().unstack()
_eu_ty_noie = [c_ for c_ in _eu_ty if c_ != 'IE']
TY_DCC = _dcy[2050] - (DC0 - IE_DC_2025) * _dcy[2030] / _dcy[2030].reindex(_eu_ty_noie).sum()
TY_DCC['IE'] = _dcy.loc['IE', 2050] - IE_DC_2025
DC_EXCL = set(_dcy.index[(_dcy.nunique(axis=1) == 1) | (_dcy.eq(0).all(axis=1))])   # identical in every year, or zero
DC_FLAG = set()
print('Fig. 3c, data centres: excluded (identical in every year or zero): %s; flagged: %s; 2025 split of %.0f TWh: %s'
      % (sorted(DC_EXCL), sorted(DC_FLAG), DC0,
         {c_: round(DC0 * _dcy.loc[c_, 2030] / _dcy[2030].reindex(_eu_ty).sum(), 2) for c_ in sorted(DC_FLAG)}))
i25c = int(np.where(years == 2025)[0][0])
def hum(k, sc, part):
    return R[k][sc][part][i50] - R[k][sc][part][i25c]
cc = sorted(R, key=lambda k: -(hum(k, 'Medium', 'ind_twh') + hum(k, 'Medium', 'res_twh')) / el[k])
EU27 = [k for k in M['EU27'] if k in R]
def _agg(sc, part):
    return sum(hum(k, sc, part) for k in EU27)
el_eu = sum(el[k] for k in EU27)
eu_codes = [iso_ty[iso[k]] for k in EU27]
rows_c = [('EU-27', 100 * _agg('Medium', 'ind_twh') / el_eu, 100 * _agg('Medium', 'res_twh') / el_eu,
           100 * (_agg('Low', 'ind_twh') + _agg('Low', 'res_twh')) / el_eu,
           100 * (_agg('High', 'ind_twh') + _agg('High', 'res_twh')) / el_eu,
           100 * TY_TOT.reindex(eu_codes).sum() / el_eu, 100 * TY_DCC.reindex(eu_codes).sum() / el_eu)]
for k in cc:
    code = iso_ty[iso[k]]
    has = code in TY_TOT.index and code not in TY_EXCL
    rows_c.append((iso[k], 100 * hum(k, 'Medium', 'ind_twh') / el[k], 100 * hum(k, 'Medium', 'res_twh') / el[k],
                   100 * (hum(k, 'Low', 'ind_twh') + hum(k, 'Low', 'res_twh')) / el[k],
                   100 * (hum(k, 'High', 'ind_twh') + hum(k, 'High', 'res_twh')) / el[k],
                   100 * TY_TOT[code] / el[k] if has else np.nan,
                   100 * TY_DCC[code] / el[k] if (code in TY_DCC.index and code not in DC_EXCL) else np.nan))
xs = np.array([0.0] + list(np.arange(1, len(cc) + 1) + 0.6))
ind = np.array([r[1] for r in rows_c]); res = np.array([r[2] for r in rows_c])
lo_ = np.array([r[3] for r in rows_c]); hi_ = np.array([r[4] for r in rows_c])
c.bar(xs, ind, 0.62, color=BLUE, edgecolor='white', lw=0.5, label='Humanoids, commercial (Medium)')
c.bar(xs, res, 0.62, bottom=ind, color=ORANGE, edgecolor='white', lw=0.5, label='Humanoids, household (Medium)')
c.vlines(xs, lo_, hi_, color=INK2, lw=0.7, label='Humanoids, Low–High')
YMAX = 100   # axis limit (%); larger values are marked with an arrow
tot_pts, dc_pts, dc_flag_pts = [], [], []
_off = []   # off-scale points, labelled after plotting: (x, value, label, marker kwargs)
DC_C = '#8f8d86'
def _place(x_, v_, lab, mk, store):
    if v_ > YMAX + 3:   # off scale: marker at the axis limit, arrow and value above it (up to +3 drawn as is)
        c.plot(x_, YMAX, ls='none', clip_on=False, zorder=4, **mk)
        c.annotate('', xy=(x_, YMAX + 6.5), xytext=(x_, YMAX + 2), annotation_clip=False,
                   arrowprops=dict(arrowstyle='-|>', lw=0.7, color=mk.get('mec', mk.get('color', INK)), mutation_scale=5))
        _off.append((x_, v_, lab))
    else:
        store.append((x_, v_))
MK_TOT = dict(marker='D', ms=3.4, mfc='white', mec=INK, mew=0.8)
MK_DC = dict(marker='o', ms=3.4, color=DC_C)
MK_DCF = dict(marker='o', ms=3.4, mfc='white', mec=DC_C, mew=0.9)
for x_, r in zip(xs, rows_c):
    t_, d_v = r[5], r[6]
    if not np.isnan(t_):
        _place(x_, t_, r[0], MK_TOT, tot_pts)
    if not np.isnan(d_v):
        _place(x_, d_v, r[0], MK_DCF if r[0] in DC_FLAG else MK_DC, dc_flag_pts if r[0] in DC_FLAG else dc_pts)
_row_x = {0: -99.0, 1: -99.0}   # values centred above their arrows (country on the x axis); second row if crowded
for x_, v_, lab in sorted(_off):
    row_ = 0 if x_ - _row_x[0] >= 2.5 else 1
    _row_x[row_] = x_
    c.text(x_, YMAX + 9.5 + 6 * row_, f'{v_:.0f}%', fontsize=5.6, va='center', ha='center', color=INK2)
print('Fig. 3c, off-scale values (> %d%%): %s' % (YMAX, {lab: round(v_) for _, v_, lab in sorted(_off)}))
c.plot(*zip(*tot_pts), ls='none', label='TYNDP 2026, all final electricity', **MK_TOT)
c.plot(*zip(*dc_pts), ls='none', label='TYNDP 2026, data centres', **MK_DC)
if dc_flag_pts:
    c.plot(*zip(*dc_flag_pts), ls='none', label='IE (TYNDP 2030 below 2025 use)', **MK_DCF)
c.axvline(0.8, color=GRID, lw=0.8, ls=(0, (2, 2)))
c.set_xticks(xs); c.set_xticklabels([r[0] for r in rows_c], rotation=90); c.tick_params(axis='x', length=0)
c.get_xticklabels()[0].set_fontweight('bold')
for lab_, r in zip(c.get_xticklabels(), rows_c):   # countries outside the EU-27 (no TYNDP values)
    if r[0] in {'UK', 'NO', 'RS', 'BA', 'MK'}:
        lab_.set_color(MUTED)
c.set_ylabel('Growth in demand, 2025–2050\n(% of current demand)'); grid(c)
c.set_xlim(-0.7, xs[-1] + 0.7); c.set_ylim(-4, YMAX + 18); c.set_yticks(range(0, YMAX + 1, 20))
c.axhline(0, color=INK2, lw=0.6)
hh, ll = c.get_legend_handles_labels()
order = [ll.index(x) for x in ['Humanoids, commercial (Medium)', 'Humanoids, household (Medium)', 'Humanoids, Low–High',
                                'TYNDP 2026, all final electricity', 'TYNDP 2026, data centres',
                                'IE (TYNDP 2030 below 2025 use)'] if x in ll]
c.legend([hh[i] for i in order], [ll[i] for i in order], loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3, handlelength=1.2, columnspacing=1.2)
letter(c, 'c', x=-0.1)
# d: demand by sector in 2050, 32 countries (bars: Medium; whiskers: Low-High)
SECTOR_GROUPS = [('Manufacturing', ['Manufacturing']),
                 ('Health and social work', ['Human health and social work activities']),
                 ('Construction', ['Construction']),
                 ('Trade', ['Wholesale and retail trade; repair of motor vehicles and motorcycles']),
                 ('Hotels and restaurants', ['Accommodation and food service activities']),
                 ('Agriculture', ['Agriculture, forestry and fishing']),
                 ('Transport and storage', ['Transportation and storage'])]
def _by_sector(sc):
    t = {}
    for k in R:
        for s_, v in R[k][sc]['twh_by_sector'].items():
            t[s_] = t.get(s_, 0.0) + float(v[i50])
    out = {'Households': float(sum(R[k][sc]['res_twh'][i50] for k in R))}
    for g, ss in SECTOR_GROUPS:
        out[g] = sum(t.get(s_, 0.0) for s_ in ss)
    out['Other services and offices'] = sum(t.values()) - sum(out[g] for g, _ in SECTOR_GROUPS)
    return out
SEC = {sc: _by_sector(sc) for sc in SC}
labs = list(SEC['Medium'])
yy = np.arange(len(labs))[::-1]
d_ = fig.add_subplot(_sg[0, 1]); d_.set_title('32 countries, 2050', loc='left', fontsize=6.8, pad=8)
for y_, k in zip(yy, labs):
    v, lo_s, hi_s = SEC['Medium'][k], SEC['Low'][k], SEC['High'][k]
    d_.barh(y_, v, 0.62, color=ORANGE if k == 'Households' else BLUE, edgecolor='white', lw=0.5)
    d_.plot([lo_s, hi_s], [y_, y_], color=INK2, lw=0.7); d_.plot([lo_s, hi_s], [y_, y_], '|', color=INK2, ms=3.5)
    d_.text(max(v, hi_s) + 3, y_, f'{v:.0f}', va='center', fontsize=6, color=INK)
d_.set_yticks(yy); d_.set_yticklabels(labs, fontsize=6); d_.tick_params(axis='y', length=0)
d_.set_xlim(0, 10 * np.ceil(max(SEC['High'].values()) * 1.18 / 10)); grid(d_, 'x')
d_.set_xlabel('Demand (TWh yr$^{-1}$)\nbars: Medium; whiskers: Low–High')
letter(d_, 'd', x=-0.95)
print('Fig. 3d, 32 countries, TWh in 2050 by sector (Low / Medium / High):',
      {k: tuple(round(SEC[sc][k], 1) for sc in SC) for k in labs})
fig.savefig(f'{HERE}/fig3_demand.png', bbox_inches='tight'); fig.savefig(f'{HERE}/fig3_demand.pdf', bbox_inches='tight'); plt.close(fig)
print('Fig. 3a, 32 countries, TWh in 2050 and 2060:', A_VALS)
# humanoid growth (Medium, 2025-2050) relative to TYNDP growth over the same period, EU countries with TYNDP data
_rel = {k: (hum(k, 'Medium', 'ind_twh') + hum(k, 'Medium', 'res_twh')) / TY_TOT[iso_ty[iso[k]]]
        for k in EU27 if iso_ty[iso[k]] not in TY_EXCL}
_rel_road = {k: (hum(k, 'Medium', 'ind_twh') + hum(k, 'Medium', 'res_twh')) / TY_ROAD[iso_ty[iso[k]]]
             for k in EU27 if iso_ty[iso[k]] not in TY_EXCL}
print('Fig. 3c, humanoids (Medium) as %% of TYNDP growth 2025-2050: median %.1f, range %.0f-%.0f, EU-27 %.1f; '
      'road transport: median %.0f, EU-27 %.0f' % (
      100 * np.median(list(_rel.values())), 100 * min(_rel.values()), 100 * max(_rel.values()),
      100 * (_agg('Medium', 'ind_twh') + _agg('Medium', 'res_twh')) / TY_TOT.reindex(eu_codes).sum(),
      100 * np.median(list(_rel_road.values())),
      100 * (_agg('Medium', 'ind_twh') + _agg('Medium', 'res_twh')) / TY_ROAD.reindex(eu_codes).sum()))
print('Fig. 3c, EU-27 TYNDP growth 2025-2050 (TWh): all %.0f, road %.0f' % (TY_TOT.reindex(eu_codes).sum(), TY_ROAD.reindex(eu_codes).sum()))
_rel_dc = {k: (hum(k, 'Medium', 'ind_twh') + hum(k, 'Medium', 'res_twh')) / TY_DCC[iso_ty[iso[k]]]
           for k in EU27 if iso_ty[iso[k]] not in DC_EXCL}
_rel_dc_noflag = {k: v for k, v in _rel_dc.items() if iso[k] not in DC_FLAG | {'IE'}}   # sensitivity without Ireland
_eu_hum = _agg('Medium', 'ind_twh') + _agg('Medium', 'res_twh')
DC_CMP = {'n_countries': len(_rel_dc), 'excluded': sorted(DC_EXCL),
          'median_pct': 100 * np.median(list(_rel_dc.values())),
          'median_pct_without_IE': 100 * np.median(list(_rel_dc_noflag.values())),
          'n_above_100': int(sum(v > 1 for v in _rel_dc.values())),
          'above_100': sorted(iso[k] for k, v in _rel_dc.items() if v > 1),
          'eu27_pct': 100 * _eu_hum / TY_DCC.reindex(eu_codes).sum(),
          'eu27_dc_growth_twh': TY_DCC.reindex(eu_codes).sum(), 'eu27_humanoid_twh': _eu_hum,
          'by_country_pct': {iso[k]: round(100 * v, 1) for k, v in sorted(_rel_dc.items(), key=lambda kv: kv[1])},
          'dc_growth_pct_of_current_demand': {r[0]: round(r[6], 1) for r in rows_c if not np.isnan(r[6])}}
print('Fig. 3c, humanoids (Medium) as %% of TYNDP data-centre growth 2025-2050: median %.0f (%d countries; %.0f without IE), '
      'EU-27 %.0f (%.0f of %.0f TWh)' % (DC_CMP['median_pct'], DC_CMP['n_countries'], DC_CMP['median_pct_without_IE'],
      DC_CMP['eu27_pct'], _eu_hum, DC_CMP['eu27_dc_growth_twh']))
_vals = DC_CMP['by_country_pct']
_lo = min(_vals, key=_vals.get)
print('Fig. 3c, data centres: humanoids exceed data-centre growth in %d of %d countries (%s); lowest share %s %.1f%%'
      % (sum(v > 100 for v in _vals.values()), len(_vals), ', '.join(k for k, v in _vals.items() if v > 100), _lo, _vals[_lo]))
print('Fig. 3c, by country (%):', DC_CMP['by_country_pct'])
print('Fig. 3c, data-centre growth as % of current demand:', DC_CMP['dc_growth_pct_of_current_demand'])

# =====================================================================================
# Fig. 4  Tornado (Medium 2050)
# =====================================================================================
s = sens.sort_values('Medium_swing', ascending=True)
# parameters whose whole range moves Medium 2050 demand by less than FIG4_MIN_RANGE_TWH are left out of the
# chart for readability; they are listed in results/model/fig4_rows_not_shown.csv for the caption
FIG4_MIN_RANGE_TWH = 5.0
_rng = (s['Medium_high_TWh'] - s['Medium_low_TWh']).abs()
_not_shown = s[_rng < FIG4_MIN_RANGE_TWH].assign(range_TWh=_rng[_rng < FIG4_MIN_RANGE_TWH].round(1))
_not_shown[['parameter', 'Medium_low_TWh', 'Medium_high_TWh', 'range_TWh']].round(1).to_csv(
    f'{RUN}/results/model/fig4_rows_not_shown.csv', index=False)
print('Fig. 4: rows not shown (range < %g TWh): %s' % (FIG4_MIN_RANGE_TWH, ', '.join(
    f'{p_} {r_:.1f}' for p_, r_ in zip(_not_shown['parameter'], _not_shown['range_TWh']))))
s = s[_rng >= FIG4_MIN_RANGE_TWH]
base = M['tot2050']['Medium']['ind_twh'] + M['tot2050']['Medium']['res_twh']
scen_tot = {k: M['tot2050'][k]['ind_twh'] + M['tot2050'][k]['res_twh'] for k in SC}
fig, ax = plt.subplots(figsize=(W2 * 0.78, 3.2 - 0.115 * len(_not_shown)))
n = len(s); yy = np.arange(n)
lo, hi = s['Medium_low_TWh'].values, s['Medium_high_TWh'].values
# adoption uncertainty: scenario range as a reference row above the engineering parameters
ys = n + 0.6
ax.barh(ys, scen_tot['High'] - scen_tot['Low'], 0.62, left=scen_tot['Low'],
        color=GRAYBAR, label='Adoption scenarios')
for k in SC:
    ax.plot(scen_tot[k], ys, marker='|', ms=9, mew=1.2, color=INK)
ax.text(scen_tot['Low'] - 3, ys, f"{scen_tot['Low']:.0f}", ha='right', va='center', fontsize=6, color=INK2)
ax.text(scen_tot['High'] + 3, ys, f"{scen_tot['High']:.0f}", ha='left', va='center', fontsize=6, color=INK2)
ax.axhline(n - 0.2, color=GRID, lw=0.8)
ax.barh(yy, lo - base, 0.62, left=base, color=BLUE, label='Value giving lower demand')
ax.barh(yy, hi - base, 0.62, left=base, color=RED, label='Value giving higher demand')
for y_, l_, h_ in zip(yy, lo, hi):
    ax.text(min(l_, h_) - 3, y_, f'{min(l_, h_):.0f}', ha='right', va='center', fontsize=6, color=INK2)
    ax.text(max(l_, h_) + 3, y_, f'{max(l_, h_):.0f}', ha='left', va='center', fontsize=6, color=INK2)
ax.plot([base, base], [-0.6, n - 0.2], color=INK, lw=0.8)
LAB = {'theta': 'Commercial robot productivity (1.125 / 0.5)',
       'eff_gain': 'Active-power trend (−1 / +1% per year)', 'shifts_mult': 'Operating shifts (×1.5 / ×0.75)',
       'charge_eff': 'Charging efficiency (95 / 85%)',
       'theta_home': 'Household robot productivity (0.9 / 0.6)', 'hh_share_2050': 'Household work taken over, 2050 ({:.0f} / {:.0f}%)'.format(*M['HH_TIME_SUMMARY']['taken_over_pct_2050_range']),
       'hh_rebound': 'Household cleaning rebound (+0 / +44%)',
       'k_field': 'Real-world adjustment factor on measured power (1.0 / 1.3)', 'walk_full_kw': 'Walking power, full-size legged (0.33 / 0.53 kW)',
       'drive_svc_kw': 'Driving power, wheeled service (0.27 / 0.35 kW)', 'inc_mult': 'Arm and load increments (×0.5 / ×2)', 'comp_mult': 'Onboard AI computing (×0.6 / ×1.6: 60 / 160 W)',
       'idle_mult': 'Idle-mode power (×0.67 / ×1.33)', 'idle_work_share': 'Idle-mode time, commercial (0 / 50% of working time)',
       'hh_light_share': 'Light legged household robots (60 / 0%)',
       'std_opt': 'Energy-optimised 10 W standby (all / none)', 'hh_off_h': 'Household robot switched off (16 / 8 h per day)',
       'hh_care_ready': 'Households keeping robot in idle mode (0 / 50%)', 'off_kw': 'Power when switched off (0 / 5 W)',
       'health_ready': 'Health and social work robots in idle mode off-shift (0 / 100%)', 'wheeled_shift': 'Wheeled share in mixed sectors (+20 / −20 points)'}
lab = list(s['parameter'].map(LAB))
ax.set_yticks(list(yy) + [ys]); ax.set_yticklabels(lab + ['Adoption: Low / Medium / High']); ax.tick_params(axis='y', length=0)
ax.get_yticklabels()[-1].set_fontweight('bold')
ax.set_ylim(-0.7, ys + 0.7)
ax.set_xlabel('Humanoid electricity demand in 2050, 32 countries (TWh yr$^{-1}$)')
ax.set_xlim(0, 270); grid(ax, 'x')
ax.legend(loc='upper center', bbox_to_anchor=(0.35, -0.23), ncol=3, handlelength=1)   # lower, as the panel is shorter
fig.tight_layout(); fig.savefig(f'{HERE}/fig4_sensitivity.png'); fig.savefig(f'{HERE}/fig4_sensitivity.pdf'); plt.close(fig)

# =====================================================================================
# Fig. 5  Charging profiles and peak contribution
# Household charging follows each country's daily rhythm from HETUS (src/household_charging.py):
# robots charge once after the evening housework ('after work'), top up after every task, or charge at
# bedtime; managed charging is spread over 23:00-06:00 or 10:00-16:00. In the once-a-day rules the robot stands on
# its dock outside housework, so idle-mode and switched-off draw comes from the grid as it occurs and the session
# recharges the housework energy. Commercial robots charge along their shifts.
# Country profiles are shifted to UTC and summed; the evening peak is 18:00-19:00 UTC (19:00-20:00 CET).
# =====================================================================================
TUS00 = f'{RUN}/data/eurostat/tus_00startime.xlsx'
TUS20 = f'{RUN}/data/eurostat/tus_20startime.csv.gz'
for _f in (TUS00, TUS20):
    if not os.path.exists(_f):
        raise FileNotFoundError(f'{_f} not found (HETUS time-of-day tables, see data/README.md)')
TCURVES, TWAVE = HCH.load_tempograms(TUS00, TUS20)
RULES = [('after_work', 'After evening housework'), ('top_up', 'Top-up after each task'), ('bedtime', 'At bedtime'),
         ('managed', 'Managed (23:00–06:00)'), ('managed_midday', 'Managed, midday (10:00–16:00)')]
MANAGED = ('managed', 'managed_midday')   # windowed rules, shown for 1 kW chargers only
CHARGERS = (1.0, 2.0)
BP = M['BASE_PARAMS']
_trend = (1 - BP['eff_gain']) ** (2050 - 2025)
P_ACT = M['hh_active_power'](BP, _trend)
_shares = M['hh_share_path'](BP)
PU = slice(HCH.PEAK_UTC[0] * 6, HCH.PEAK_UTC[1] * 6)                  # 10-min slots of the peak hour (UTC)
COUNTRY_PROF, COUNTRY_INFO, COUNTRY_USE, DOCK, SESSION_KWH = {}, {}, {}, {}, {}
ONCE = ('after_work', 'bedtime', 'managed', 'managed_midday')   # once-a-day rules: idle mode and switched off on the dock
# Peak loads use the 2050 robot-years (mean of the start- and end-of-year fleets), the basis of annual energy, for
# commercial and household robots alike.
RY = {sc: {c: R[c][sc]['ry_res'][i50] for c in R} for sc in SC}


def share_local(c, rule, kw):
    """Share of a country's household robots charging, 144 slots in local time. Once-a-day rules: a robot in a session
    draws kw, of which kw minus its dock draw charges the battery, so the share is (load - dock) / (kw - dock).
    Top-up: load / kw (robots charging at full power)."""
    x = COUNTRY_PROF[c][kw][rule]
    return (x - DOCK[c]) / (kw - DOCK[c]) if rule in ONCE else x / kw


for c in R:
    cur, src_ = HCH.curves_for(c, TCURVES, TWAVE)
    a_h = float(M['hh_active_hours'](c, BP, _shares)[i50])
    # fleet share active and battery-side energy per slot: inputs for flexible charging in energy system models
    _ih, _pi, _oh, _po = M['hh_nonwork'](BP, a_h)    # ready hours (incl. idle-ready) and off power
    COUNTRY_USE[c] = HCH.robot_day(cur, a_h, float(_ih), P_ACT, float(_pi), float(_po))
    SESSION_KWH[c], DOCK[c] = HCH.dock_split(*COUNTRY_USE[c], P_ACT, BP['charge_eff'])   # kWh per session; dock kW per robot
    COUNTRY_PROF[c] = {}
    for kw in CHARGERS:
        prof, e_day = HCH.country_profiles(cur, a_h, float(_ih), P_ACT, float(_pi), float(_po), BP['charge_eff'], kw)
        COUNTRY_PROF[c][kw] = prof
    _e_batt = COUNTRY_USE[c][1]
    COUNTRY_INFO[c] = {'data': src_, 'active_h': round(a_h, 2), 'kwh_per_day': round(e_day, 2),
                       'session_kwh_per_day': round(SESSION_KWH[c], 2),   # housework energy, recharged once a day
                       'battery_kwh_between_windows': {'night': round(HCH.battery_between_windows(_e_batt, *HCH.NIGHT), 2),
                                                       'midday': round(HCH.battery_between_windows(_e_batt, *HCH.MIDDAY), 2)},
                       # housework energy alone (idle-mode and switched-off time spent on the dock, as in the model's pack check)
                       'battery_kwh_housework_between_windows': {
                           w_: round(HCH.battery_between_windows(COUNTRY_USE[c][0] * P_ACT * HCH.DT, *getattr(HCH, w_.upper())), 2)
                           for w_ in ('night', 'midday')},
                       'end_of_housework_median': HCH.median_time(HCH.end_of_work_distribution(cur[HCH.HC])),
                       'bedtime_median': HCH.median_time(HCH.bedtime_distribution(cur[HCH.PC])),
                       'share_charging_local_19_20_pct': {f'{r}, {kw:g} kW': round(100 * float(share_local(c, r, kw)[114:120].mean()), 1)
                                                         for kw in CHARGERS for r, _ in RULES[:3]}}


# Sensitivity case: household chargers of 0.5 kW, robots charging after the evening housework
SLOW_KW = 0.5
_slow = {}
for c in R:
    cur, _ = HCH.curves_for(c, TCURVES, TWAVE)
    a_h = float(M['hh_active_hours'](c, BP, _shares)[i50])
    _ih, _pi, _oh, _po = M['hh_nonwork'](BP, a_h)
    _slow[c] = HCH.country_profiles(cur, a_h, float(_ih), P_ACT, float(_pi), float(_po), BP['charge_eff'], SLOW_KW)[0]['after_work']
HH_SLOW = {'charger_kw': SLOW_KW,
           'household_addition_at_peak_gw_2050': {sc: round(float(sum(HCH.to_utc(_slow[c], c) * RY[sc][c]
                                                                       for c in R)[PU].mean() / 1e6), 2) for sc in SC},
           # mean session length: housework energy at 0.5 kW, of which the dock draw takes its share
           'hours_to_recharge_housework_energy': round(float(np.mean([HCH.session_share(
               HCH.end_of_work_distribution(HCH.curves_for(c, TCURVES, TWAVE)[0][HCH.HC]), SESSION_KWH[c], SLOW_KW, DOCK[c]).sum()
               * HCH.DT for c in R])), 1)}


def household_gw(sc, rule, kw, countries=None):
    """Household charging load, 144 slots in UTC (GW), 2050 robot-years; all 32 countries unless given."""
    return sum(HCH.to_utc(COUNTRY_PROF[c][kw][rule], c) * RY[sc][c] for c in (countries or R)) / 1e6


def dock_gw(sc, countries=None):
    """Dock draw of household robots in idle mode or switched off (once-a-day rules), 144 slots in UTC (GW), 2050."""
    return sum(HCH.to_utc(DOCK[c], c) * RY[sc][c] for c in (countries or R)) / 1e6


def charging_share(sc, rule, kw, countries=None):
    """Share of household robots charging, 144 slots in UTC, Europe (robot-year weighted)."""
    cs = list(countries or R)
    return sum(HCH.to_utc(share_local(c, rule, kw), c) * RY[sc][c] for c in cs) / sum(RY[sc][c] for c in cs)


def charging_gw(sc, rule, kw, countries=None):
    """Household load of robots charging (sessions or top-up), without the dock draw, 144 slots in UTC (GW)."""
    x = household_gw(sc, rule, kw, countries)
    return x - dock_gw(sc, countries) if rule in ONCE else x


h = np.arange(24)
shift = np.where((h >= 6) & (h < 22), 1.0, 0.6); shift = shift / shift.sum()   # commercial, shift-coupled
# The annual peak falls on a working day. Commercial work (and its charging) is concentrated on working days: workers
# who do not usually work at weekends (Eurostat lfsa_qoe_3b3, by occupation and country) work Monday to Friday. Idle-ready and sleep
# energy is the same every day. DAY_MULT scales a country's average-day commercial energy to a working day or weekend day.
def day_mult(c, sc, day='working'):
    # weekend shares by country and sector, weighted by the occupations robots replace (model: WEEKEND_SHARE)
    d = R[c][sc]; ind = d['ind_twh'][i50]
    extra = d['ind_twh_wd_extra' if day == 'working' else 'ind_twh_we_extra'][i50]
    return (ind + extra) / ind if ind > 0 else 1.0


def peaks(countries=None):
    """(commercial, household) addition to the 18:00-19:00 UTC peak (GW) by scenario and charging rule."""
    cs = list(countries or R)
    out_ = {}
    for sc in SC:
        # local evening hour in every time zone falls in the day shift
        ind_peak = sum(R[c][sc]['ind_twh'][i50] * day_mult(c, sc) for c in cs) * 1e3 / 365 * shift[19]
        for rule, lab in RULES:
            for kw in (CHARGERS if rule not in MANAGED else (1.0,)):
                res_peak = float(household_gw(sc, rule, kw, cs)[PU].mean())
                out_[(sc, f'{lab}, {kw:g} kW' if rule not in MANAGED else lab)] = (ind_peak, res_peak)
    return out_


# Commercial charging rules. Shift-coupled (central): all commercial charging follows operation. Single-shift robots
# (all robots in sectors run for 1x human hours, half at 1.5x, three-quarters at 1.25x, none at 2x) work when people
# do paid work (HETUS) and recharge their last pack either when work ends or overnight (23:00-06:00); multi-shift
# robots stay shift-coupled. The robots that work on a given day recharge their last pack: on a working day all except
# a share of the weekend workers (1 - 2w/7, w = weekend share of their work), on a weekend day 5w/7.
LAST_GRID = M['BATTERY_KWH'] * M['USABLE_PACK_FRACTION'] / BP['charge_eff']     # last pack, grid side (kWh)
COM_RULES = [('shift', 'Shift-coupled'), ('end_of_workday', 'End of workday'), ('managed', 'Managed (23:00–06:00)')]
WORK = {c: HCH.curves_for(c, TCURVES, TWAVE)[0]['work'] for c in R}
assert all(np.isfinite(v).all() for v in WORK.values()), 'paid-work curves incomplete'
COM_PROF = {}                     # (country, rule) -> kW per single-shift robot, 144 slots local time, 2050


def ss_day(c, sc, day='working'):
    """Single-shift commercial robots on a working or weekend day: (energy, TWh/yr basis, and share of them working)."""
    d = R[c][sc]
    extra = d['ind_twh_single_shift_wd_extra' if day == 'working' else 'ind_twh_single_shift_we_extra'][i50]
    work = d['ind_twh_single_shift_work'][i50]
    return d['ind_twh_single_shift'][i50] + extra, (min(5 / 7 * (work + extra) / work, 1.0) if work > 0 else 0.0)


def commercial_local(c, sc, rule, day='working'):
    """Commercial charging load of one country, 144 slots in local time (GW), 2050, on a working or weekend day."""
    d = R[c][sc]
    ind = d['ind_twh'][i50] * day_mult(c, sc, day)
    n1 = float(M['exposure'](d['fleet_single_shift'])[i50])        # robot-years, as for energy
    if rule == 'shift' or n1 <= 0:
        return ind * 1e3 / 365 * np.repeat(shift, 6)
    ss, share_working = ss_day(c, sc, day)
    prof = HCH.commercial_single_shift(WORK[c], ss * 1e9 / 365 / n1, LAST_GRID, M['CHARGER_KW']['industrial'], rule,
                                       share_working)
    if sc == 'Medium' and day == 'working':
        COM_PROF[(c, rule)] = prof
    return (ind - ss) * 1e3 / 365 * np.repeat(shift, 6) + prof * n1 / 1e6


def commercial_gw(sc, rule, countries=None):
    """Commercial charging load, 144 slots in UTC (GW), 2050."""
    return sum(HCH.to_utc(commercial_local(c, sc, rule), c) for c in (countries or R))


COM_PEAK = {sc: {lab: float(commercial_gw(sc, r)[PU].mean()) for r, lab in COM_RULES} for sc in SC}
for sc in SC:                     # shift-coupled reproduces the commercial value used in peaks()
    assert abs(COM_PEAK[sc]['Shift-coupled'] - sum(R[c][sc]['ind_twh'][i50] * day_mult(c, sc) for c in R) * 1e3 / 365 * shift[19]) < 1e-6
_ss_share = {k: sum(R[c]['Medium'][k][i50] for c in R) for k in ('ind_twh_single_shift', 'ind_twh', 'fleet_single_shift', 'fleet_ind')}
COM_INFO = {'single_shift_share_of_commercial_energy_pct': round(100 * _ss_share['ind_twh_single_shift'] / _ss_share['ind_twh'], 1),
            'single_shift_share_of_commercial_fleet_pct': round(100 * _ss_share['fleet_single_shift'] / _ss_share['fleet_ind'], 1),
            'end_of_work_median_local': {c: HCH.median_time(HCH.end_of_work_distribution(WORK[c])) for c in R},
            'last_pack_kwh_grid': round(LAST_GRID, 2)}
_n1 = {c: float(M['exposure'](R[c]['Medium']['fleet_single_shift'])[i50]) for c in R}
COM_INFO['single_shift_charging_end_of_work_at_peak_europe_pct'] = round(100 * sum(
    HCH.to_utc(HCH.session_share(HCH.end_of_work_distribution(WORK[c]), LAST_GRID, M['CHARGER_KW']['industrial']), c)[PU].mean()
    * ss_day(c, 'Medium')[1] * _n1[c] for c in R) / sum(_n1.values()), 1)
print('Commercial charging at the 18:00-19:00 UTC peak, 2050 (GW):', {sc: {k: round(v, 1) for k, v in d.items()} for sc, d in COM_PEAK.items()})
print('  single-shift share of commercial energy / fleet, Medium 2050: %.1f%% / %.1f%%' % (
    COM_INFO['single_shift_share_of_commercial_energy_pct'], COM_INFO['single_shift_share_of_commercial_fleet_pct']))
print('  single-shift robots ending work and charging in the peak hour (working days): %.1f%%' % COM_INFO['single_shift_charging_end_of_work_at_peak_europe_pct'])

PEAK, SHARE_EU = peaks(), {}
for rule, lab in RULES[:3]:
    for kw in CHARGERS:
        SHARE_EU[f'{lab}, {kw:g} kW'] = round(100 * float(charging_share('Medium', rule, kw)[PU].mean()), 1)

# Comparison values on matching country sets.
# ENTSO-E Statistical Factsheet 2025: coincident peak of the member TSOs, 14 Jan 2025, 18:00-19:00 UTC, 445,038 MW.
# Great Britain is not an ENTSO-E member (UK value at that hour not published) and Malta has no TSO; the sum includes
# five countries outside this study, whose load at that hour is subtracted.
ENTSOE_PEAK_2025_MW = 445038
ENTSOE_NOT_STUDIED_MW = {'Switzerland': 9496, 'Albania': 1527, 'Montenegro': 517, 'Moldova': 837, 'Kosovo': 1301}
ENTSOE_COUNTRIES = [c for c in R if c not in ('United Kingdom', 'Malta')]
ENTSOE_MATCHED_GW = (ENTSOE_PEAK_2025_MW - sum(ENTSOE_NOT_STUDIED_MW.values())) / 1e3
EU27_COUNTRIES = [c for c in M['EU27'] if c in R]
TYNDP_PEAK_2050_GW = M['TYNDP26']['peak_2050_GW']        # TYNDP 2026 NT+, EU27 peak electricity demand 2050
PEAK_CMP = {}
for name, cs, ref in (('entsoe_2025_members', ENTSOE_COUNTRIES, ENTSOE_MATCHED_GW),
                      ('tyndp_2050_eu27', EU27_COUNTRIES, TYNDP_PEAK_2050_GW)):
    pk = peaks(cs)
    PEAK_CMP[name] = {'countries': len(cs), 'reference_peak_gw': round(ref, 1),
                      'addition_gw': {f'{k[0]}|{k[1]}': round(v[0] + v[1], 2) for k, v in pk.items()},
                      'share_of_peak_pct': {f'{k[0]}|{k[1]}': round(100 * (v[0] + v[1]) / ref, 2) for k, v in pk.items()}}
print(f'Peak comparison: ENTSO-E 2025 members in this study ({len(ENTSOE_COUNTRIES)} countries), '
      f'{ENTSOE_MATCHED_GW:.1f} GW; EU27 ({len(EU27_COUNTRIES)}) vs TYNDP 2050, {TYNDP_PEAK_2050_GW} GW')
for name, d in PEAK_CMP.items():
    for k in ('Medium|After evening housework, 1 kW', 'Medium|After evening housework, 2 kW', 'Medium|Managed (23:00–06:00)',
              'High|After evening housework, 1 kW', 'High|After evening housework, 2 kW'):
        print(f'  {name:20s} {k:42s} {d["addition_gw"][k]:6.1f} GW  {d["share_of_peak_pct"][k]:5.2f}%')

t = M['tot2050']['Medium']
CET = lambda x: np.roll(x, 6)                                          # UTC -> CET (UTC+1)
hourly = lambda x: x.reshape(24, 6).mean(axis=1)
ind_gw = hourly(CET(commercial_gw('Medium', 'shift')))   # working day, shift-coupled; GW by hour, CET
DOCK_C = '#a6cbe3'   # light blue: household draw on the dock, stacked on the commercial bars
RC = {'after_work': ORANGE, 'top_up': '#009e73', 'bedtime': INK2, 'managed': AQUA, 'managed_midday': YELLOW}   # midday = solar, yellow
LS = {'after_work': '-', 'top_up': (0, (4, 1.5)), 'bedtime': (0, (1, 1.2)), 'managed': (0, (5, 1.2, 1.2, 1.2)),
      'managed_midday': (0, (7, 1.5))}   # dash-dot, not colour alone; midday window, long dashes
fig = plt.figure(figsize=(W2, 2.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.42)
# a: total charging load by hour, Medium 2050, 1 kW household chargers
ax = fig.add_subplot(gs[0, 0])
ax.bar(h, ind_gw, 0.85, color=BLUE, edgecolor='white', lw=0.4, label='Commercial')
dock_h = hourly(CET(dock_gw('Medium')))
ax.bar(h, dock_h, 0.85, bottom=ind_gw, color=DOCK_C, edgecolor='white', lw=0.4, label='Household, on the dock')
def _on(x, thr):
    """Hours with household charging above thr, plus one hour either side (cyclic), so a line branches off the
    common level instead of overlapping other lines where no household robot charges."""
    m = x > thr
    return m | np.roll(m, 1) | np.roll(m, -1)


for rule, lab in RULES:
    hh_ = hourly(CET(household_gw('Medium', rule, 1.0)))
    chg_ = hourly(CET(charging_gw('Medium', rule, 1.0)))     # shown where robots charge, above the dock layer
    ax.step(np.r_[h, 24] - 0.5, np.r_[np.where(_on(chg_, 0.1), ind_gw + hh_, np.nan), np.nan], where='post',
            color=RC[rule], ls=LS[rule], lw=1.1, label=lab)
ax.axvspan(18.5, 19.5, color=GRID, zorder=0)
ax.text(19, 1.01, 'peak', transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=5.4, color=INK2)
ax.set_xticks([0, 6, 12, 18, 23]); ax.set_xlim(-0.6, 23.6); ax.set_ylim(0, None)
ax.set_xlabel('Hour of day (CET)'); ax.set_ylabel('Charging load (GW)'); grid(ax)
ax.set_title('Charging load, Medium 2050, 1 kW', loc='left', fontsize=6.8, pad=9)
letter(ax, 'a', x=-0.28)
# b: share of household robots charging, Europe (1 kW) with country range for 'after work'
ax = fig.add_subplot(gs[0, 1])
for rule, lab in RULES:   # managed windows shown too (an even spread over the window, not observed behaviour)
    eu = hourly(CET(charging_share('Medium', rule, 1.0))) * 100
    ax.plot(h, np.where(_on(eu, 0.2), eu, np.nan), color=RC[rule], ls=LS[rule], lw=1.1, label=lab)
ax.axvspan(18.5, 19.5, color=GRID, zorder=0)
ax.set_xticks([0, 6, 12, 18, 23]); ax.set_xlim(-0.6, 23.6); ax.set_ylim(0, None)
ax.set_xlabel('Hour of day (CET)'); ax.set_ylabel('Household robots charging (%)'); grid(ax)
ax.set_title('Household robots charging, 1 kW', loc='left', fontsize=6.8)
letter(ax, 'b', x=-0.2)
# c: addition to the evening peak by scenario and charging rule (bars 1 kW, ticks 2 kW)
ax = fig.add_subplot(gs[0, 2])
RULES_C = RULES   # both managed windows shown (they add the same at 19-20 CET)
x = np.arange(3); wbar = 0.17; NR = len(RULES_C)
for j, (rule, lab) in enumerate(RULES_C):
    for i_, sc in enumerate(SC):
        key = f'{lab}, 1 kW' if rule not in MANAGED else lab
        ind_peak, res_peak = PEAK[(sc, key)]
        xx = i_ + (j - (NR - 1) / 2) * wbar
        ax.bar(xx, ind_peak, wbar * 0.9, color=BLUE, edgecolor='white', lw=0.4)
        dk = float(dock_gw(sc)[PU].mean()) if rule in ONCE else 0.0   # draw on the dock at the peak, below the charging
        if dk > 0:
            ax.bar(xx, dk, wbar * 0.9, bottom=ind_peak, color=DOCK_C, edgecolor='white', lw=0.4)
        ax.bar(xx, res_peak - dk, wbar * 0.9, bottom=ind_peak + dk, color=RC[rule], edgecolor='white', lw=0.4)
        if rule not in MANAGED:
            r2 = PEAK[(sc, f'{lab}, 2 kW')][1]
            ax.plot([xx - wbar * 0.3, xx + wbar * 0.3], [ind_peak + r2] * 2, color=INK, lw=0.9)
        # range of the total when commercial robots charge at the end of the workday or are managed (1 kW households)
        lo_ = ind_peak + res_peak - (COM_PEAK[sc]['Shift-coupled'] - COM_PEAK[sc]['Managed (23:00–06:00)'])
        hi_ = ind_peak + res_peak + (COM_PEAK[sc]['End of workday'] - COM_PEAK[sc]['Shift-coupled'])
        ax.plot([xx, xx], [lo_, hi_], color=INK2, lw=0.6, zorder=4, solid_capstyle='butt')
        ax.plot([xx], [hi_], marker=(2, 0, 90), ms=2.6, mew=0.6, color=INK2, zorder=4)
        ax.plot([xx], [lo_], marker=(2, 0, 90), ms=2.6, mew=0.6, color=INK2, zorder=4)
SHORT = {'after_work': 'After housework', 'top_up': 'Top-up', 'bedtime': 'Bedtime', 'managed': 'Managed, night',
         'managed_midday': 'Managed, midday'}
pos = [i_ + (j - (NR - 1) / 2) * wbar for i_ in range(3) for j in range(NR)]
ax.set_xticks(pos); ax.set_xticklabels([SHORT[r] for _ in SC for r, _l in RULES_C], rotation=90, fontsize=5.2)
ax.tick_params(axis='x', length=0, pad=1.5)
ymax = 1.15 * max(max(v[0] + v[1] for v in PEAK.values()),
                  max(d['End of workday'] - d['Shift-coupled'] for d in COM_PEAK.values()) + max(v[0] + v[1] for v in PEAK.values()))
ax.set_ylim(0, ymax)
for i_, sc in enumerate(SC):
    ax.text(i_, 0.985 * ymax, sc, ha='center', va='top', fontsize=6.2)
ax.set_ylabel('Addition to evening peak (GW)'); grid(ax)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.set_title('Evening peak hour, 2050', loc='left', fontsize=6.8)
letter(ax, 'c', x=-0.2)
fig.legend(handles=[Patch(color=BLUE, label='Commercial (shift-coupled)'),
                    Patch(color=DOCK_C, label='Household, idle mode or off on the dock\n(all rules except top-up)')]
           + [Line2D([], [], color=RC[r], ls=LS[r], lw=1.6, label=f'Household: {l[0].lower() + l[1:]}') for r, l in RULES]
           + [Line2D([], [], color=INK, lw=0.9, label='2 kW household chargers (c)'),
              Line2D([], [], color=INK2, lw=0.6, label='Range: commercial charging managed\nor at end of workday (c)')],
           loc='lower center', bbox_to_anchor=(0.5, -0.27), ncol=3, handlelength=2.2, fontsize=5.8, frameon=False)
fig.savefig(f'{HERE}/fig5_charging.png', bbox_inches='tight'); fig.savefig(f'{HERE}/fig5_charging.pdf', bbox_inches='tight'); plt.close(fig)

# ---------- numbers used in text
out = {'fig1_daily_kwh': FIG1, 'hh_hours_2050': round(hh_h, 2), 'humanoidable': round(100 * hw, 1), 'reach': round(100 * reach, 1),
       'peaks': {f'{k[0]}|{k[1]}': (round(v[0], 2), round(v[1], 2), round(v[0] + v[1], 2)) for k, v in PEAK.items()},
       'peak_comparison': PEAK_CMP,
       'household_slow_charger': HH_SLOW,
       'commercial_charging': {'peak_gw_2050': {sc: {k: round(v, 2) for k, v in d.items()} for sc, d in COM_PEAK.items()}, **COM_INFO},
       'charging': {'peak_hour': '18:00-19:00 UTC (19:00-20:00 CET)',
                    'share_charging_at_peak_europe_pct': SHARE_EU,
                    'medium_profile_peak_GW': {lab: round(float(np.max(ind_gw + hourly(CET(household_gw('Medium', r, 1.0))))), 1)
                                                 for r, lab in RULES},
                    'medium_household_peak_GW': {lab: round(float(np.max(hourly(CET(household_gw('Medium', r, 1.0))))), 1)
                                                   for r, lab in RULES},
                    'medium_household_peak_hour_CET': {lab: int(np.argmax(hourly(CET(household_gw('Medium', r, 1.0)))))
                                                         for r, lab in RULES},
                    'medium_household_load_12_13_CET_GW': {lab: round(float(hourly(CET(household_gw('Medium', r, 1.0)))[12]), 1)
                                                             for r, lab in RULES},
                    'battery_kwh_between_windows_fleet_mean': {w_: round(float(np.average(
                        [COUNTRY_INFO[c]['battery_kwh_between_windows'][w_] for c in R],
                        weights=[RY['Medium'][c] for c in R])), 2) for w_ in ('night', 'midday')},
                    'battery_kwh_housework_between_windows_fleet_mean': {w_: round(float(np.average(
                        [COUNTRY_INFO[c]['battery_kwh_housework_between_windows'][w_] for c in R],
                        weights=[RY['Medium'][c] for c in R])), 2) for w_ in ('night', 'midday')},
                    'battery_kwh_between_windows_max_country': {w_: max(
                        (COUNTRY_INFO[c]['battery_kwh_between_windows'][w_], c) for c in R) for w_ in ('night', 'midday')},
                    'battery_kwh_housework_between_windows_max_country': {w_: max(
                        (COUNTRY_INFO[c]['battery_kwh_housework_between_windows'][w_], c) for c in R) for w_ in ('night', 'midday')},
                    'usable_pack_kwh': round(M['BATTERY_KWH'] * M['USABLE_PACK_FRACTION'], 2),
                    'countries': COUNTRY_INFO}}
import json; print(json.dumps(out, indent=1))
