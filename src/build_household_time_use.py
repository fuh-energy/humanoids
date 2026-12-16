"""Daily time per person on the seven household tasks, by country: data/compiled/household_time_use.csv.

Sources, in order of preference:
  1. Eurostat HETUS (table tus_00age, data/eurostat/tus_00age.csv.gz): "time spent" by all persons (participants and
     non-participants), averaged over all days, latest round per country (2010, else 2000). 21 study countries.
  2. OECD Time Use Database, 2026 edition (data/oecd/oecd_time_use_database_2026.xlsx, sheet "Total"), converted to
     the HETUS categories: Croatia, Denmark, Ireland, Portugal and Sweden. Each OECD category is scaled by the median
     ratio of HETUS to OECD values over the countries in both sources; routine housework is split into kitchen,
     cleaning, laundry and pets & garden in the proportions of the country's reference countries (below), and child
     care, where the OECD gives none, is their average.
  3. The average of nearby countries with HETUS data (REFERENCE): Czechia, Slovakia, Malta, Cyprus, Bosnia and
     Herzegovina and North Macedonia.
Adult care has no HETUS category in tus_00age. It keeps the estimates of data/parameters/household_time_use_hetus.xlsx
(labelled as estimates); countries not in that file take the average of the countries in ADULT_CARE_PROXY.

HETUS categories (Eurostat acl00) for the model's tasks:
  kitchen      Food management except dish washing + Dish washing
  cleaning     Cleaning dwelling
  laundry      Laundry + Ironing
  shopping     Shopping and services
  childcare    Childcare, except teaching, reading and talking + Teaching, reading and talking with child
  pets_garden  Gardening; other pet care + Caring for pets + Walking the dog. Tending domestic animals (mostly livestock
               kept for own use, up to 24 minutes a day in Bulgaria) is left out: it is farm work, not pet care.
OECD categories: 2.1 routine housework (kitchen + cleaning + laundry + pets_garden), 2.2 shopping, 2.3.1 child care.

Usage (from the repository root; run_all.py runs it): python src/build_household_time_use.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HETUS = ROOT / 'data' / 'eurostat' / 'tus_00age.csv.gz'
OECD = ROOT / 'data' / 'oecd' / 'oecd_time_use_database_2026.xlsx'
SHEET = ROOT / 'data' / 'parameters' / 'household_time_use_hetus.xlsx'
OUT = ROOT / 'data' / 'compiled' / 'household_time_use.csv'

TASKS = ['kitchen', 'cleaning', 'laundry', 'shopping', 'childcare', 'adult_care', 'pets_garden']
HOUSEWORK = ['kitchen', 'cleaning', 'laundry', 'pets_garden']
ACL = {'kitchen': ['Food management except dish washing', 'Dish washing'],
       'cleaning': ['Cleaning dwelling'],
       'laundry': ['Laundry', 'Ironing'],
       'shopping': ['Shopping and services'],
       'childcare': ['Childcare, except teaching, reading and talking', 'Teaching, reading and talking with child'],
       'pets_garden': ['Gardening; other pet care', 'Caring for pets', 'Walking the dog']}
OECD_ROWS = {'housework': ('2.1', 'routine housework'), 'shopping': ('2.2', 'shopping'),
             'childcare': ('2.3.1', 'child care')}

COUNTRIES = ['Austria', 'Belgium', 'Bulgaria', 'Croatia', 'Cyprus', 'Czechia', 'Denmark', 'Estonia', 'Finland', 'France',
             'Germany', 'Greece', 'Hungary', 'Ireland', 'Italy', 'Latvia', 'Lithuania', 'Luxembourg', 'Malta',
             'Netherlands', 'Poland', 'Portugal', 'Romania', 'Slovakia', 'Slovenia', 'Spain', 'Sweden',
             'Bosnia and Herzegovina', 'North Macedonia', 'Norway', 'Serbia', 'United Kingdom']
OECD_CONVERTED = ['Croatia', 'Denmark', 'Ireland', 'Portugal', 'Sweden']
# Nearby countries with HETUS data: bordering where any have data, else the nearest
REFERENCE = {'Croatia': ['Slovenia', 'Hungary', 'Serbia'], 'Denmark': ['Germany', 'Norway'],
             'Ireland': ['United Kingdom'], 'Portugal': ['Spain'], 'Sweden': ['Norway', 'Finland'],
             'Czechia': ['Germany', 'Poland', 'Austria'], 'Slovakia': ['Poland', 'Hungary', 'Austria'],
             'Malta': ['Italy'], 'Cyprus': ['Greece'], 'Bosnia and Herzegovina': ['Serbia'],
             'North Macedonia': ['Serbia', 'Bulgaria', 'Greece']}
# Adult care for countries without an estimate in SHEET (as in the model until December 2026)
ADULT_CARE_PROXY = {'Norway': ['Denmark', 'Finland', 'Sweden'],
                    'Serbia': ['Croatia', 'Slovenia', 'Bulgaria', 'Romania'],
                    'Bosnia and Herzegovina': ['Croatia', 'Slovenia', 'Bulgaria', 'Romania'],
                    'North Macedonia': ['Croatia', 'Slovenia', 'Bulgaria', 'Romania']}
SHEET_NAMES = {'BE': 'Belgium', 'DE': 'Germany', 'EE': 'Estonia', 'FI': 'Finland', 'FR': 'France', 'GR': 'Greece',
               'IT': 'Italy', 'LV': 'Latvia', 'LT': 'Lithuania', 'LU': 'Luxembourg', 'NL': 'Netherlands', 'PL': 'Poland',
               'RO': 'Romania', 'SI': 'Slovenia', 'ES': 'Spain', 'HU': 'Hungary', 'GB': 'United Kingdom',
               'BG': 'Bulgaria', 'DK': 'Denmark', 'IE': 'Ireland', 'HR': 'Croatia', 'MT': 'Malta', 'AT': 'Austria',
               'PT': 'Portugal', 'SE': 'Sweden', 'SK': 'Slovakia', 'CZ': 'Czechia', 'CY': 'Cyprus'}


def hetus():
    """Hours per person per day by country and task, latest HETUS round, and the round used."""
    d = pd.read_csv(HETUS)
    d = d[(d['unit'] == 'Time spent (hh:mm)') & (d['sex'] == 'Total') & (d['age'] == 'Total')]
    h = d['OBS_VALUE'].astype(str).str.split(':', expand=True)
    d = d.assign(h=pd.to_numeric(h[0], errors='coerce') + pd.to_numeric(h[1], errors='coerce') / 60)
    piv = d.pivot_table(index=['geo', 'TIME_PERIOD'], columns='acl00', values='h', aggfunc='first')
    for acts in ACL.values():
        missing = [a for a in acts if a not in piv.columns]
        if missing:
            raise SystemExit(f'{HETUS} lacks the activities {missing}')
    vals = pd.DataFrame({k: piv[v].sum(axis=1, min_count=len(v)) for k, v in ACL.items()})
    out, rnd = {}, {}
    for g in sorted({g for g, _ in vals.index}):
        for y in (2010, 2000):
            if (g, y) in vals.index and vals.loc[(g, y)].notna().all():
                out[g], rnd[g] = vals.loc[(g, y)].to_dict(), y
                break
    return out, rnd


def oecd():
    """OECD hours per day (housework, shopping, child care), survey year and age group, by country."""
    t = pd.read_excel(OECD, sheet_name='Total', header=None)
    head = [str(v).replace('*', '').strip() for v in t.iloc[0]]
    rows = {(str(a).strip(), str(b).strip()): i for i, (a, b) in enumerate(zip(t[0], t[1]))}
    out = {}
    for j, name in enumerate(head):
        if j < 2 or name in ('nan', 'Country', ''):
            continue
        rec = {'year': str(t.iat[1, j]), 'age': str(t.iat[2, j])}
        for k, key in OECD_ROWS.items():
            v = t.iat[rows[key], j]
            rec[k] = float(v) / 60 if v not in (None, '..') and not pd.isna(v) else np.nan
        out[name] = rec
    return out


def main():
    H, rnd = hetus()
    O = oecd()
    sheet = pd.read_excel(SHEET, sheet_name='Länderübersicht', header=3, usecols='B:Q', nrows=28)
    adult = {SHEET_NAMES[i]: float(v) for i, v in zip(sheet['ISO'], sheet.iloc[:, 10])}
    for c, prox in ADULT_CARE_PROXY.items():
        adult[c] = float(np.mean([adult[p] for p in prox]))

    # conversion ratios, HETUS / OECD, median over countries in both sources
    both = sorted(set(H) & set(O) & set(COUNTRIES))
    ratio, spread = {}, {}
    for k in OECD_ROWS:
        r = [(sum(H[g][t] for t in HOUSEWORK) if k == 'housework' else H[g][k]) / O[g][k]
             for g in both if O[g][k] > 0]
        ratio[k], spread[k] = float(np.median(r)), (float(min(r)), float(max(r)), len(r))

    rows = []
    for c in COUNTRIES:
        if c in H:
            v, src = dict(H[c]), f'Eurostat HETUS, {rnd[c]} round (tus_00age)'
        else:
            ref = REFERENCE[c]
            mean = {t: float(np.mean([H[g][t] for g in ref])) for t in ACL}
            if c in OECD_CONVERTED:
                o = O[c]
                hw = ratio['housework'] * o['housework']
                hw_ref = sum(mean[t] for t in HOUSEWORK)
                v = {t: hw * mean[t] / hw_ref for t in HOUSEWORK}
                v['shopping'] = ratio['shopping'] * o['shopping']
                cc_note = ''
                if np.isnan(o['childcare']):
                    v['childcare'], cc_note = mean['childcare'], f"; child care from {', '.join(ref)}"
                else:
                    v['childcare'] = ratio['childcare'] * o['childcare']
                src = (f"OECD Time Use Database 2026, survey {o['year']} (ages {o['age']}), converted; "
                       f"housework split as in {', '.join(ref)}{cc_note}")
            else:
                v, src = mean, f"Average of {', '.join(ref)} (HETUS)"
        v['adult_care'] = adult[c]
        rows.append({'country': c, **{t: round(v[t], 4) for t in TASKS}, 'source': src,
                     'adult_care_source': 'Estimate (household_time_use_hetus.xlsx)' if c not in ADULT_CARE_PROXY
                     else f"Average of the estimates for {', '.join(ADULT_CARE_PROXY[c])}"})
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, lineterminator='\n')
    print(f'Household time use: {OUT.relative_to(ROOT)} ({len(out)} countries; '
          f"{sum(c in H for c in COUNTRIES)} HETUS, {len(OECD_CONVERTED)} OECD-converted, "
          f"{len(COUNTRIES) - sum(c in H for c in COUNTRIES) - len(OECD_CONVERTED)} from nearby countries)")
    for k in OECD_ROWS:
        lo, hi, n = spread[k]
        print(f'  HETUS/OECD ratio, {k}: median {ratio[k]:.3f} over {n} countries (range {lo:.2f}-{hi:.2f})')
    return out


if __name__ == '__main__':
    main()
