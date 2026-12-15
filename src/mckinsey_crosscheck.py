# McKinsey cross-check of the occupational humanoidability scores (Supplementary Note 1, Supplementary Fig. 1).
#
# The model scores each ISCO-08 major group (with sector overrides) from Morgan Stanley's occupational
# adoptability shares (ISCO_OPTIONALITY in humanoid_model.py). Here every score is rescaled by the ratio of
# McKinsey's physical share of work hours to Morgan Stanley's share for the US occupation groups (SOC major groups)
# behind it, employment-weighted, so the mapping to ISCO-08 and the sector overrides stay the same. Two McKinsey
# readings: all physical work, and physical work excluding work that also needs social and emotional capabilities.
# The model itself is not changed: it is loaded with the alternative scores (settings ISCO_OPTIONALITY and
# ISCO_OPTIONALITY_OVERRIDES) and the 2050 results are compared.
#
# Input: data/activity/ms_vs_mckinsey_occupation_groups.csv (22 SOC major groups; US employment, Morgan Stanley
# adoptable share, McKinsey physical share of hours and the part of it that also needs social-emotional skills,
# read from the McKinsey Global Institute report "Agents, robots, and us", 2025).
# Output: results/mckinsey_crosscheck.json, figures/figS_occupation_scores.png
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'src'))
from model_loader import load_model
CSV = os.path.join(REPO, 'data', 'activity', 'ms_vs_mckinsey_occupation_groups.csv')

g = pd.read_csv(CSV)
g.columns = ['group', 'emp', 'ms', 'mck', 'se', 'mck_ex', 'low']
SHORT = {'Construction and extraction': 'constr', 'Production': 'prod', 'Farming, fishing and forestry': 'farm',
         'Building and grounds cleaning': 'clean', 'Installation, maintenance and repair': 'maint',
         'Healthcare support': 'hsupp', 'Food preparation and serving': 'food', 'Personal care and service': 'pcare',
         'Protective service': 'prot', 'Transportation and material moving': 'transp', 'Sales and related': 'sales',
         'Healthcare practitioners and technical': 'hprac', 'Life, physical and social science': 'sci',
         'Architecture and engineering': 'eng', 'Educational instruction and library': 'educ',
         'Office and administrative support': 'office', 'Management': 'mgmt',
         'Arts, design, entertainment, sports, media': 'arts', 'Business and financial operations': 'bus',
         'Legal': 'legal', 'Community and social service': 'comm', 'Computer and mathematical': 'comp'}
g['key'] = g['group'].map(SHORT)
G = g.set_index('key')

# SOC groups behind each ISCO-08 score (as in the comments of ISCO_OPTIONALITY and its overrides)
PROF = ['hprac', 'educ', 'eng', 'bus', 'comp', 'legal', 'sci', 'comm', 'arts']
COMP = {'OC1': ['mgmt'], 'OC2': PROF, 'OC3': ['hprac', 'eng', 'sci', 'bus', 'legal', 'arts', 'comp'],
        'OC4': ['office'], 'OC5': ['food', 'pcare', 'prot', 'sales'], 'OC6': ['farm'], 'OC7': ['constr', 'maint'],
        'OC8': ['prod', 'transp'], 'OC9': ['clean', 'constr'], 'OC0': ['prot']}
OCOMP = {('Human health and social work activities', 'OC2'): ['hprac'],
         ('Human health and social work activities', 'OC3'): ['hprac'],
         ('Human health and social work activities', 'OC5'): ['hsupp'],
         ('Education', 'OC2'): ['educ'], ('Information and communication', 'OC2'): ['comp'],
         ('Financial and insurance activities', 'OC2'): ['bus'], ('Financial and insurance activities', 'OC3'): ['bus'],
         ('Professional, scientific and technical activities', 'OC2'): ['legal', 'eng', 'bus'],
         ('Transportation and storage', 'OC8'): ['transp'],
         ('Accommodation and food service activities', 'OC5'): ['food']}


def wavg(groups, col):
    s = G.loc[groups]
    return float((s['emp'] * s[col]).sum() / s['emp'].sum())


def rescale(v, groups, col):
    ms = wavg(groups, 'ms')
    return v * wavg(groups, col) / ms if ms > 0 else wavg(groups, col) / 100


MS_MODEL = {}   # the model with Morgan Stanley's scores, loaded once


def run_model(col=None, se_fraction=None):
    """The model with Morgan Stanley scores (col=None) or McKinsey-rescaled ones."""
    if not MS_MODEL:
        MS_MODEL.update(load_model())
    if col is None and se_fraction is None:
        return MS_MODEL
    base, over = MS_MODEL['ISCO_OPTIONALITY'], MS_MODEL['ISCO_OPTIONALITY_OVERRIDES']
    if se_fraction is None:
        f = lambda v, grp: rescale(v, grp, col)
    else:   # McKinsey physical excl. social-emotional, plus a fraction of the social-emotional part
        f = lambda v, grp: rescale(v, grp, 'mck_ex') + se_fraction * (rescale(v, grp, 'mck') - rescale(v, grp, 'mck_ex'))
    return load_model(ISCO_OPTIONALITY={k: f(v, COMP[k]) for k, v in base.items()},
                      ISCO_OPTIONALITY_OVERRIDES={k: f(v, OCOMP[k]) for k, v in over.items()})


def summarise(ns):
    er = ns['emp_rows']; H = ns['_H']
    E = np.nan_to_num(er['Employed Persons'])
    hshare = sum(e * H(c, s) for e, c, s in zip(E, er['Country'], er['Economic Sector (NACE Rev. 2)'])) / E.sum()
    out = {'humanoidable_share': hshare, 'scenarios': {}}
    tot = ns['tot2050']; res = ns['results']
    for sc in ns['scenarios']:
        target = ns['TARGETS'][sc]['ind_share']
        feasible = ns['_worker_eq_share'](10.0, sc)
        twh = tot[sc]['ind_twh'] + tot[sc]['res_twh']
        by_c = {c: res[c][sc]['ind_twh'][ns['idx_2050']] + res[c][sc]['res_twh'][ns['idx_2050']] for c in res}
        out['scenarios'][sc] = {'twh_2050': twh, 'ind_twh_2050': tot[sc]['ind_twh'], 'res_twh_2050': tot[sc]['res_twh'],
                                'target_share': target, 'reachable_share': feasible, 'capped': bool(target >= feasible),
                                'worker_eq_share': tot[sc]['worker_eq'] / tot[sc]['employment'],
                                'country_share': {c: v / twh for c, v in by_c.items()}}
    return out


def draw():
    """Supplementary Fig. 1 from results/mckinsey_crosscheck.json and the occupation-group table."""
    d = json.load(open(os.path.join(REPO, 'results', 'mckinsey_crosscheck.json')))
    fam = 'Arial' if any('Arial' in f.name for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
    plt.rcParams.update({'font.family': fam, 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5,
                         'ytick.labelsize': 6.5, 'legend.fontsize': 6.5, 'axes.linewidth': 0.6,
                         'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
                         'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 400, 'axes.edgecolor': '#52514e', 'xtick.color': '#52514e',
                         'ytick.color': '#52514e', 'axes.labelcolor': '#0b0b0b', 'text.color': '#0b0b0b',
                         'legend.frameon': False, 'pdf.fonttype': 42})
    INK2, MUTED, GRID = '#52514e', '#8a8983', '#e4e3df'
    COLS = ['#0072b2', '#d55e00', '#cc79a7']
    SCL = ('Low', 'Medium', 'High')
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.09, 3.2), gridspec_kw={'width_ratios': [1.25, 1], 'wspace': 0.32})
    # a: Morgan Stanley vs McKinsey by US occupation group
    # label positions in data coordinates (x, y, ha, leader line)
    LABEL = {'constr': ('Construction', 61, 75.5, 'center', False), 'prod': ('Production', 38, 77, 'center', True),
             'farm': ('Farming', 51, 82, 'center', True), 'maint': ('Maintenance and repair', 75, 81, 'center', True),
             'clean': ('Cleaning', 75.5, 67, 'left', False), 'hsupp': ('Healthcare support', 69, 60.5, 'left', True),
             'food': ('Food preparation', 48.5, 52, 'center', True), 'pcare': ('Personal care', 44.5, 63, 'right', False),
             'prot': ('Protective service', 38.5, 57, 'right', False), 'transp': ('Transport', 66, 53, 'left', False),
             'sales': ('Sales', 20.8, 49, 'center', False), 'hprac': ('Health practitioners', 33.5, 41, 'left', False),
             'sci': ('Life sciences', 13.5, 41, 'right', False), 'eng': ('Engineering', 13, 37, 'left', False),
             'educ': ('Education', 13, 30, 'left', False), 'office': ('Office support', 13.5, 23.5, 'left', False),
             'mgmt': ('Management', 41, 12, 'left', False), 'arts': ('Arts and media', 15, 11.5, 'left', False),
             'bus': ('Business and finance', 7.5, 8, 'left', False), 'legal': ('Legal', 0.5, -3.8, 'center', False),
             'comm': ('Community services', 9, 2.5, 'left', False), 'comp': ('Computing', 7, -3.8, 'left', False)}
    a.plot([0, 85], [0, 85], ls='--', lw=0.6, color=MUTED, zorder=1)
    a.text(35, 32, '1:1', rotation=40, color=MUTED, fontsize=6, ha='center', va='center')
    size = lambda e: 9 * e
    a.scatter(G['mck'], G['ms'], s=size(G['emp']), color=COLS[0], alpha=0.55, edgecolor='white', lw=0.4, zorder=3)
    for k, r in G.iterrows():
        lab, tx, ty, ha, line = LABEL[k]
        a.annotate(lab, (r['mck'], r['ms']), xytext=(tx, ty), textcoords='data', fontsize=5.6, color=INK2,
                   ha=ha, va='center', arrowprops=dict(arrowstyle='-', lw=0.4, color=MUTED, shrinkA=1, shrinkB=2)
                   if line else None, zorder=4,
                   bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none', alpha=0.85))   # keeps the 1:1 line off the text
    for e, x in ((2, 50), (8, 62), (16, 75)):
        a.scatter([x], [-4], s=size(e), color=COLS[0], alpha=0.55, edgecolor='white', lw=0.4, clip_on=False)
        a.text(x + {2: 2.2, 8: 3.6, 16: 5.2}[e], -4, f'{e}M', va='center', fontsize=6)
    a.text(63, 3, 'US employment', ha='center', fontsize=6)
    a.set_xlim(-3, 85); a.set_ylim(-9, 85)
    a.set_xlabel('McKinsey: physical share of work hours (%)')
    a.set_ylabel('Morgan Stanley: humanoid-adoptable share (%)')
    a.grid(color=GRID, lw=0.5); a.set_axisbelow(True)
    # b: 2050 demand by scenario under the three score sets
    runs = list(d['runs'].items())
    names = ['Morgan Stanley (model)', 'McKinsey, all physical work', 'McKinsey, physical work\nexcl. social\u2013emotional']
    x = np.arange(3); wbar = 0.26
    for j, (k, r) in enumerate(runs):
        vals = [r['scenarios'][sc]['twh_2050'] for sc in SCL]
        cap = [r['scenarios'][sc]['capped'] for sc in SCL]
        b.bar(x + (j - 1) * wbar, vals, wbar * 0.92, color=COLS[j],
              label=f"{names[j]} ({100 * r['humanoidable_share']:.1f}%)", zorder=3)
        for xi, v, c in zip(x + (j - 1) * wbar, vals, cap):
            b.text(xi, v + 3, f'{v:.0f}' + ('*' if c else ''), ha='center', va='bottom', fontsize=5.8)
    b.set_xticks(x); b.set_xticklabels(list(SCL))
    b.set_ylabel('Demand in 2050 (TWh yr$^{-1}$)')
    b.set_ylim(0, 340); b.grid(axis='y', color=GRID, lw=0.5); b.set_axisbelow(True)
    b.legend(title='Occupational scores (humanoidable share)', loc='upper left', fontsize=6, title_fontsize=6,
             alignment='left', handlelength=1.2)
    b.text(0.03, 0.66, '* Target exceeds the work that\n   can be reached by 2050: capped',
           transform=b.transAxes, fontsize=5.8, color=INK2, va='top')
    for ax, l in ((a, 'a'), (b, 'b')):
        ax.text(-0.14, 1.02, l, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')
    os.makedirs(os.path.join(REPO, 'figures'), exist_ok=True)
    fig.savefig(os.path.join(REPO, 'figures', 'figS_occupation_scores.png'), bbox_inches='tight')
    fig.savefig(os.path.join(REPO, 'figures', 'figS_occupation_scores.pdf'), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    runs = {'Morgan Stanley (model)': summarise(run_model()),
            'McKinsey, all physical work': summarise(run_model('mck')),
            'McKinsey, physical work excl. social-emotional': summarise(run_model('mck_ex'))}
    # Share of the social-emotional physical work robots must take on for the Medium target to stay reachable
    lo, hi = 0.0, 1.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        ns = run_model(se_fraction=mid)
        sc = 'Medium'
        if ns['TARGETS'][sc]['ind_share'] >= ns['_worker_eq_share'](10.0, sc):
            lo = mid
        else:
            hi = mid
    threshold = 0.5 * (lo + hi)
    ms = runs['Morgan Stanley (model)']
    for k, r in runs.items():
        for sc, v in r['scenarios'].items():
            d = {c: abs(v['country_share'][c] - ms['scenarios'][sc]['country_share'][c]) for c in v['country_share']}
            v['max_country_share_change_pp'] = 100 * max(d.values())
            v['max_country_share_change_country'] = max(d, key=d.get)
    w = G['emp']
    stats = {'pearson_r': float(np.corrcoef(G['ms'], G['mck'])[0, 1]),
             'spearman_rho': float(pd.Series(G['ms'].values).rank().corr(pd.Series(G['mck'].values).rank())),
             'us_ms_share': float((w * G['ms']).sum() / w.sum()), 'us_mck_share': float((w * G['mck']).sum() / w.sum()),
             'us_mck_ex_share': float((w * G['mck_ex']).sum() / w.sum())}
    out = {'runs': {k: {'humanoidable_share': r['humanoidable_share'],
                        'scenarios': {sc: {kk: vv for kk, vv in v.items() if kk != 'country_share'}
                                      for sc, v in r['scenarios'].items()}} for k, r in runs.items()},
           'medium_reachable_if_social_emotional_fraction_at_least': threshold, 'soc_group_stats': stats}
    os.makedirs(os.path.join(REPO, 'results'), exist_ok=True)
    json.dump(out, open(os.path.join(REPO, 'results', 'mckinsey_crosscheck.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))
    draw()
