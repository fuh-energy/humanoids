"""
Activity mix of humanoidable work by NACE sector (and for households), from US occupation data.

For every US occupation (SOC 2018) the share of the workday spent
    walking      -> robot state 'locomotion'
    standing     -> robot state 'standing manipulation'
    load         -> robot state 'load handling' (lifting or carrying > 1 lb)
    sitting      -> seated work (robot sits or stands: a modelling decision)
is built from two sources:
  * BLS Occupational Requirements Survey (ORS, 2023 final): mean percent of the day standing (walking
    included) and sitting, and lifting/carrying duration by weight class (seldom, occasionally,
    frequently, constantly = up to 2%, 2%-1/3, 1/3-2/3, 2/3+ of the day; midpoints used).
  * O*NET Work Context: 'Spend Time Standing / Walking or Running / Sitting' (share of respondents in five
    categories never .. continually; midpoints 0, 25, 50, 75, 95%) to split ORS standing time into
    standing and walking. Where ORS has no estimate, O*NET (normalised to 100%) is used instead.
Load handling (loads above 10 lb = 4.5 kg; lighter items count as manipulation) is taken out of standing
and walking time in proportion.

Occupations are mapped SOC 2018 -> SOC 2010 -> ISCO-08 (BLS crosswalks), weighted by US employment
(OEWS May 2025), and averaged to ISCO-08 major groups. Each sector's mix weights the ISCO groups by
the model's humanoidable employment (Eurostat lfsa_eisn2 x Morgan Stanley optionality, Europe-32 pooled),
as in humanoid_model.py. Within an ISCO group, a sector uses the US occupation families that
belong to it (SECTOR_SOC_FILTER), e.g. healthcare practitioners for professionals in health.

Households: HETUS tasks mapped to analogous paid occupations, weighted by HETUS time x the share
robots take over in 2050 (Hertog et al. 2023 mean), as in the model.
"""
import os
import re
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, 'data', 'activity')
OUT = os.path.join(ROOT, 'results', 'activity')
os.makedirs(OUT, exist_ok=True)

ONET_MID = {1: 0.0, 2: 0.25, 3: 0.50, 4: 0.75, 5: 0.95}
ORS_FREQ_MID = {'seldom': 0.01, 'occasionally': (0.02 + 1 / 3) / 2, 'frequently': 0.5, 'constantly': (2 / 3 + 1) / 2}

# ---------------------------------------------------------------------------- helpers
def fmt_soc(c):
    c = re.sub(r'\D', '', str(c))
    return f'{c[:2]}-{c[2:6]}' if len(c) >= 6 else None

def broad(c):  return c[:6] + '0'
def minor(c):  return c[:5] + '00'
def major(c):  return c[:2] + '-0000'

def num(v):
    if isinstance(v, (int, float)) and not pd.isna(v):
        return float(v)
    s = str(v).strip()
    m = re.match(r'^<\s*([\d.]+)$', s)
    if m:
        return float(m.group(1)) / 2
    m = re.match(r'^>\s*([\d.]+)$', s)
    if m:
        return (float(m.group(1)) + 100) / 2
    try:
        return float(s)
    except ValueError:
        return np.nan

# ---------------------------------------------------------------------------- O*NET
wc = pd.read_excel(os.path.join(D, 'onet_work_context.xlsx'))
ELEM = {'4.C.2.d.1.a': 'sit', '4.C.2.d.1.b': 'stand', '4.C.2.d.1.d': 'walk',
        '4.C.2.d.1.g': 'hands', '4.C.3.d.3': 'pace',
        '4.C.2.a.1.c': 'out_exposed', '4.C.2.a.1.d': 'out_cover'}
x = wc[wc['Element ID'].isin(ELEM) & (wc['Scale ID'] == 'CXP')].copy()
x['item'] = x['Element ID'].map(ELEM)
x['soc'] = x['O*NET-SOC Code'].str[:7]
x['p'] = x['Data Value'] / 100
x['mid'] = x['Category'].map(ONET_MID)
x['pace_hi'] = x['Category'].isin([4, 5]).astype(float)        # pace: very or extremely important
x['daily'] = (x['Category'] == 5).astype(float)                # outdoors: every day
e = x.assign(v=np.where(x['item'] == 'pace', x['p'] * x['pace_hi'],
                        np.where(x['item'].str.startswith('out_'), x['p'] * x['daily'], x['p'] * x['mid'])))
onet_code = e.groupby(['O*NET-SOC Code', 'soc', 'item'])['v'].sum().unstack('item')
onet = onet_code.groupby('soc').mean()
onet['outdoor'] = onet[['out_exposed', 'out_cover']].max(axis=1)   # share of workers outdoors every day
print(f'O*NET: {len(onet_code)} O*NET-SOC codes -> {len(onet)} SOC 2018 occupations')

# ---------------------------------------------------------------------------- ORS
ors = pd.read_excel(os.path.join(D, 'ors_2023_final.xlsx'), sheet_name='ORS 2023 dataset',
                    dtype={'SOC 2018 CODE': str})
ors['soc'] = ors['SOC 2018 CODE'].map(lambda c: fmt_soc(c.zfill(6)) if c != '0' else '00-0000')
ors['val'] = ors['ESTIMATE'].map(num)
txt = ors['ESTIMATE TEXT']
stand = ors[txt == 'Percent of day where standing is required, mean'].groupby('soc')['val'].first() / 100
sit = ors[txt == 'Percent of day where sitting is required, mean'].groupby('soc')['val'].first() / 100

lc = ors[ors['CATEGORY'] == 'Lifting or carrying'].copy()
pat = re.compile(r'lifting or carrying (.+?) is required, (seldom|occasionally|frequently|constantly)')
lc[['cls', 'freq']] = lc['ESTIMATE TEXT'].str.extract(pat)
lc = lc[~lc['cls'].isin(['no weight', 'negligible weight'])].dropna(subset=['cls'])

def wclass(c):
    lo = re.findall(r'(\d+)', c)
    lo = int(lo[0]) if lo else 0
    return '<=10 lb' if lo < 10 else ('11-25 lb' if lo < 25 else ('26-50 lb' if lo < 50 else '>50 lb'))
lc['wcls'] = lc['cls'].map(wclass)
lc['t'] = lc['val'].fillna(0) / 100 * lc['freq'].map(ORS_FREQ_MID)
load_cls = lc.groupby(['soc', 'wcls'])['t'].sum().unstack('wcls').fillna(0)
# loads up to 10 lb (4.5 kg) count as manipulation; load handling is lifting or carrying more than 10 lb
load = load_cls.drop(columns=['<=10 lb']).sum(axis=1).clip(upper=1)
stairs = ors[txt == 'Percent of workers, climbing work-related ramps or stairs is required'].groupby('soc')['val'].first() / 100
ors_occ = pd.DataFrame({'stand_walk': stand, 'sit_ors': sit, 'load': load})
for c in load_cls.columns:
    ors_occ['load ' + c] = load_cls[c]
print(f'ORS: standing for {stand.notna().sum()} codes, lifting for {load.notna().sum()} codes')

# ---------------------------------------------------------------------------- crosswalks
c18 = pd.read_excel(os.path.join(D, 'soc_2010_to_2018_crosswalk.xlsx'), header=8)
c18 = c18.dropna(subset=['2018 SOC Code'])
for _c in ('2010 SOC Code', '2018 SOC Code'):
    c18[_c] = c18[_c].astype(str).str.strip()
s18_to_10 = c18.groupby('2018 SOC Code')['2010 SOC Code'].apply(list).to_dict()
ci = pd.read_excel(os.path.join(D, 'isco08_soc2010_crosswalk.xlsx'), sheet_name='2010 SOC to ISCO-08', header=6)
ci = ci.dropna(subset=['ISCO-08 Code'])
ci['2010 SOC Code'] = ci['2010 SOC Code'].astype(str).str.strip()
ci['ISCO-08 Code'] = ci['ISCO-08 Code'].astype(str).str.zfill(4)
s10_to_isco = ci.groupby('2010 SOC Code')['ISCO-08 Code'].apply(list).to_dict()

def isco_codes(soc18):
    s10 = s18_to_10.get(soc18)
    if s10 is None:                           # OEWS broad/aggregate codes: use all detailed codes below
        pref = soc18.rstrip('0').rstrip('-')
        s10 = sum((v for k, v in s18_to_10.items() if k.startswith(pref)), [])
    out = sum((s10_to_isco.get(s, []) for s in s10), [])
    return out

# ---------------------------------------------------------------------------- OEWS employment
oe = pd.read_excel(os.path.join(D, 'oews_national_M2025.xlsx'))
oe = oe[oe['O_GROUP'] == 'detailed'].copy()
oe['emp'] = pd.to_numeric(oe['TOT_EMP'], errors='coerce')
oe = oe.dropna(subset=['emp'])
oe['soc'] = oe['OCC_CODE'].astype(str).str.strip()

# ---------------------------------------------------------------------------- occupation profiles
def lookup(series_or_df, code, cols=None):
    for k in (code, broad(code), minor(code), major(code)):
        if k in series_or_df.index:
            r = series_or_df.loc[k]
            if cols is None:
                if not pd.isna(r):
                    return r, k
            elif not r[cols].isna().any():
                return r, k
    return None, None

def onet_lookup(code):
    if code in onet.index:
        return onet.loc[code]
    for pref in (code[:6], code[:5], code[:4], code[:2]):   # broad, minor, (sub)group averages
        sub = onet[onet.index.str.startswith(pref)]
        if len(sub):
            return sub.mean()
    return None

rows = []
for _, r in oe.iterrows():
    code = r['soc']
    on = onet_lookup(code)
    sw, k_sw = lookup(stand, code)
    ld, k_ld = lookup(load, code)
    on_tot = on['stand'] + on['walk'] + on['sit']
    if sw is None:                          # no ORS: O*NET normalised
        sw = (on['stand'] + on['walk']) / on_tot
    walk_share = on['walk'] / (on['stand'] + on['walk']) if (on['stand'] + on['walk']) > 0 else 0.5
    ld = 0.0 if ld is None else min(float(ld), sw)
    walk = (sw - ld) * walk_share
    stnd = (sw - ld) * (1 - walk_share)
    cls = {}
    for c in [c for c in ors_occ.columns if c.startswith('load ')]:
        v, _ = lookup(ors_occ[c], code)
        cls[c] = 0.0 if v is None else float(v)
    isc = isco_codes(code)
    st, _ = lookup(stairs, code)
    rows.append(dict(soc=code, title=r['OCC_TITLE'], emp=r['emp'], walk=walk, stand=stnd, load=ld, sit=1 - sw,
                     hands=on['hands'], pace=on['pace'], outdoor=on['outdoor'], stairs=np.nan if st is None else float(st), src_standing=k_sw or 'O*NET', src_load=k_ld or 'none',
                     isco=isc, **cls))
occ = pd.DataFrame(rows)
occ['ors_detail'] = (occ['src_standing'] == occ['soc'])
print(f"Occupations: {len(occ)}, {occ.emp.sum()/1e6:.1f}M US jobs; ORS standing at detailed level for "
      f"{occ.loc[occ.ors_detail,'emp'].sum()/occ.emp.sum():.0%} of jobs, no ISCO match for "
      f"{occ.loc[occ.isco.str.len()==0,'emp'].sum()/occ.emp.sum():.1%}")

# split employment over mapped ISCO codes -> major groups OC0..OC9
long = []
for _, r in occ.iterrows():
    if not r['isco']:
        continue
    n = len(r['isco'])
    for ic in r['isco']:
        # manual seated work: crafts, machine operators and elementary occupations (ISCO 7-9), but not drivers
        # and mobile plant operators (ISCO 83), whose seated work goes to autonomous vehicles, not humanoids
        manual = ic[0] in '789' and not ic.startswith('83')
        long.append((r['soc'], 'OC' + ic[0], r['emp'] / n, r['emp'] / n * manual))
og = pd.DataFrame(long, columns=['soc', 'isco', 'w', 'wm']).groupby(['soc', 'isco'])[['w', 'wm']].sum().reset_index()
og = og.merge(occ.drop(columns=['isco', 'emp']), on='soc')
og['sit_manual'] = og['sit'] * og['wm'] / og['w']
STATE = ['walk', 'stand', 'load', 'sit']
EXTRA = ['sit_manual', 'hands', 'pace', 'outdoor', 'stairs', 'load <=10 lb', 'load 11-25 lb', 'load 26-50 lb', 'load >50 lb']

def wavg(df):
    w = df['w']
    out = {}
    for c in STATE + EXTRA:
        ok = df[c].notna()
        out[c] = float(np.average(df.loc[ok, c], weights=w[ok])) if ok.any() else np.nan
    out['us_jobs_m'] = w.sum() / 1e6
    out['ors_detail_share'] = float(np.average(df['ors_detail'], weights=w))
    return pd.Series(out)

# ---------------------------------------------------------------------------- sector filters
# US occupation families (SOC prefixes) used for an ISCO group in a given sector; else the whole group
SECTOR_SOC_FILTER = {
    'Agriculture, forestry and fishing': {'OC9': ['45-', '37-3'], 'OC8': ['45-', '53-'], 'OC7': ['45-', '49-']},
    'Mining and quarrying': {'OC7': ['47-', '49-'], 'OC8': ['47-5', '53-', '51-'], 'OC9': ['47-', '53-7']},
    'Manufacturing': {'OC7': ['49-', '51-'], 'OC8': ['51-', '53-7'], 'OC9': ['51-', '53-7']},
    'Electricity, gas, steam and air conditioning supply': {'OC7': ['47-', '49-'], 'OC8': ['51-8']},
    'Water supply; sewerage, waste management and remediation activities': {'OC8': ['51-8', '53-'], 'OC9': ['53-7', '37-']},
    'Construction': {'OC7': ['47-'], 'OC8': ['47-', '53-'], 'OC9': ['47-', '53-7']},
    'Transportation and storage': {'OC4': ['43-5'], 'OC8': ['53-'], 'OC9': ['53-7']},
    'Wholesale and retail trade; repair of motor vehicles and motorcycles': {'OC5': ['41-'], 'OC7': ['49-'], 'OC9': ['53-7', '41-']},
    'Accommodation and food service activities': {'OC5': ['35-'], 'OC9': ['35-', '37-']},
    'Administrative and support service activities': {'OC5': ['33-'], 'OC9': ['37-']},
    'Human health and social work activities': {'OC2': ['29-1'], 'OC3': ['29-2'], 'OC5': ['31-', '39-9'], 'OC9': ['37-']},
    'Arts, entertainment and recreation': {'OC5': ['39-']},
    'Other service activities': {'OC5': ['39-'], 'OC7': ['49-']},
    'Information and communication': {'OC2': ['15-']},
    'Financial and insurance activities': {'OC2': ['13-'], 'OC3': ['13-']},
    'Public administration and defence; compulsory social security': {'OC5': ['33-']},
    'Education': {'OC2': ['25-'], 'OC5': ['25-9', '39-9']},
}
group_all = og.groupby('isco').apply(wavg)

def group_profile(sector, g):
    pref = SECTOR_SOC_FILTER.get(sector, {}).get(g)
    sub = og[og['isco'] == g]
    if pref:
        s2 = sub[sub['soc'].str.startswith(tuple(pref))]
        if s2['w'].sum() > 0:
            return wavg(s2), 'filtered'
    return group_all.loc[g], 'all'

# ---------------------------------------------------------------------------- Eurostat weights
ISCO_OPT = {'OC1': 0.12, 'OC2': 0.20, 'OC3': 0.25, 'OC4': 0.24, 'OC5': 0.55, 'OC6': 0.67, 'OC7': 0.68,
            'OC8': 0.55, 'OC9': 0.68, 'OC0': 0.30}
OPT_OVR = {('Human health and social work activities', 'OC2'): 0.41,
           ('Human health and social work activities', 'OC3'): 0.41,
           ('Human health and social work activities', 'OC5'): 0.66, ('Education', 'OC2'): 0.33,
           ('Information and communication', 'OC2'): 0.00, ('Financial and insurance activities', 'OC2'): 0.06,
           ('Financial and insurance activities', 'OC3'): 0.06,
           ('Professional, scientific and technical activities', 'OC2'): 0.10,
           ('Transportation and storage', 'OC8'): 0.35, ('Accommodation and food service activities', 'OC5'): 0.64}
LABEL = {'Managers': 'OC1', 'Professionals': 'OC2', 'Technicians': 'OC3', 'Clerical': 'OC4',
         'Service and sales': 'OC5', 'Skilled agricultural': 'OC6', 'Craft': 'OC7', 'Plant and machine': 'OC8',
         'Elementary': 'OC9', 'Armed forces': 'OC0'}
COUNTRIES = ['Austria', 'Belgium', 'Bosnia and Herzegovina', 'Bulgaria', 'Croatia', 'Cyprus', 'Czechia', 'Denmark',
             'Estonia', 'Finland', 'France', 'Germany', 'Greece', 'Hungary', 'Ireland', 'Italy', 'Latvia', 'Lithuania',
             'Luxembourg', 'Malta', 'Netherlands', 'North Macedonia', 'Norway', 'Poland', 'Portugal', 'Romania',
             'Serbia', 'Slovakia', 'Slovenia', 'Spain', 'Sweden', 'United Kingdom']
SECTORS = ['Agriculture, forestry and fishing', 'Mining and quarrying', 'Manufacturing',
           'Electricity, gas, steam and air conditioning supply',
           'Water supply; sewerage, waste management and remediation activities', 'Construction',
           'Transportation and storage', 'Wholesale and retail trade; repair of motor vehicles and motorcycles',
           'Accommodation and food service activities', 'Administrative and support service activities',
           'Human health and social work activities', 'Arts, entertainment and recreation', 'Other service activities',
           'Information and communication', 'Financial and insurance activities', 'Real estate activities',
           'Professional, scientific and technical activities',
           'Public administration and defence; compulsory social security', 'Education',
           'Activities of extraterritorial organisations and bodies']
eu = pd.read_csv(os.path.join(ROOT, 'data', 'eurostat', 'lfsa_eisn2.csv'))
eu = eu[eu['geo'].isin(COUNTRIES)]
latest = eu.dropna(subset=['OBS_VALUE']).groupby('geo')['TIME_PERIOD'].max()
eu = eu[eu['TIME_PERIOD'] == eu['geo'].map(latest)]
eu['isco'] = eu['isco08'].map(lambda s: next((v for k, v in LABEL.items() if str(s).startswith(k)), None))
eu = eu.dropna(subset=['isco', 'OBS_VALUE'])
eu['opt'] = [OPT_OVR.get((n, c), ISCO_OPT[c]) for n, c in zip(eu['nace_r2'], eu['isco'])]
eu['w'] = eu['OBS_VALUE'] * eu['opt']
W = eu.groupby(['nace_r2', 'isco'])['w'].sum()
E_ALL = eu.groupby(['nace_r2', 'isco'])['OBS_VALUE'].sum()

sec_rows, detail = [], []
for s in SECTORS:
    if s not in W.index.get_level_values(0):
        continue
    ws = W.loc[s]
    ws = ws[ws > 0]
    profs = {}
    for g in ws.index:
        p, how = group_profile(s, g)
        profs[g] = p
        detail.append(dict(sector=s, isco=g, weight=ws[g] / ws.sum(), profile=how, **{k: p[k] for k in STATE}))
    P = pd.DataFrame(profs).T
    wt = ws / ws.sum()
    rec = {c: float((P[c] * wt).sum()) for c in STATE + EXTRA}
    rec['ors_detail_share'] = float((P['ors_detail_share'] * wt).sum())
    ea = E_ALL.loc[s].reindex(P.index).fillna(0)                 # all workers, for the EWCS check
    rec['load_all_workers'] = float((P['load'] * ea).sum() / ea.sum())
    rec['emp_all_k'] = float(E_ALL.loc[s].sum())
    rec['emp_humanoidable_k'] = float(ws.sum())
    rec['sector'] = s
    sec_rows.append(rec)
sec = pd.DataFrame(sec_rows).set_index('sector')

# ---------------------------------------------------------------------------- households
HH_SOC = {'kitchen': ['35-2014', '35-2021', '35-9021'], 'cleaning': ['37-2012'], 'laundry': ['51-6011'],
          'shopping': ['53-7065'], 'childcare': ['39-9011'], 'adult_care': ['31-1122', '31-1121'],
          'pets_garden': ['39-2021', '37-3011']}
hertog = {'cooking': (0.800, 0.458, 0.617), 'dishwashing': (0.770, 0.920, 0.692), 'cleaning': (0.660, 0.995, 0.681),
          'laundry': (0.760, 0.889, 0.662), 'gardening': (0.760, 0.362, 0.486), 'pet_care': (0.593, 0.108, 0.525),
          'childcare': (0.084, 0.003, 0.558), 'adult_care': (0.520, 0.060, 0.538)}
g = {k: float(np.mean(v)) for k, v in hertog.items()}
share2050 = {'kitchen': (g['cooking'] + g['dishwashing']) / 2, 'cleaning': g['cleaning'], 'laundry': g['laundry'],
             'shopping': 0.10, 'childcare': g['childcare'], 'adult_care': g['adult_care'],
             'pets_garden': (g['gardening'] + g['pet_care']) / 2}
# time per person on each task, unweighted mean over the EU-27 and the United Kingdom
# (data/compiled/household_time_use.csv, written by src/build_household_time_use.py)
tu = pd.read_csv(os.path.join(ROOT, 'data', 'compiled', 'household_time_use.csv'))
tu = tu[~tu['country'].isin(['Norway', 'Serbia', 'Bosnia and Herzegovina', 'North Macedonia'])]
hh_hours = tu[['kitchen', 'cleaning', 'laundry', 'shopping', 'childcare', 'adult_care', 'pets_garden']].mean().to_dict()
occ_i = occ.set_index('soc').assign(sit_manual=lambda d: d['sit'] * d['isco'].map(lambda l: np.mean([c[0] in '789' and not c.startswith('83') for c in l]) if l else 0))
hh_rows = []
for task, socs in HH_SOC.items():
    present = [s for s in socs if s in occ_i.index] or [c for c in occ_i.index if c[:6] in {s[:6] for s in socs}]
    p = occ_i.loc[present, STATE + EXTRA].mean()
    hh_rows.append(dict(task=task, socs=', '.join(present), robot_h=hh_hours[task] * share2050[task], **p.to_dict()))
hh = pd.DataFrame(hh_rows).set_index('task')
hh['weight'] = hh['robot_h'] / hh['robot_h'].sum()
hh_mix = {c: float((hh[c] * hh['weight']).sum()) for c in STATE + EXTRA}
sec.loc['Households (robot share of HETUS tasks, 2050)'] = pd.Series(hh_mix)

# ---------------------------------------------------------------------------- outputs
sec_out = sec[STATE + EXTRA + ['ors_detail_share', 'emp_all_k', 'emp_humanoidable_k']].round(3)
# Robot mix: desk, office and driving work (seated time outside ISCO 7-9, and ISCO 83) is not humanoid work and is
# dropped; seated manual work stays as its own state. Check: the humanoidable share fits in the remaining time.
keep = sec['walk'] + sec['stand'] + sec['load'] + sec['sit_manual']
robot = pd.DataFrame({'locomotion': sec['walk'] / keep, 'standing_manipulation': sec['stand'] / keep,
                      'load_handling': sec['load'] / keep, 'seated_manual': sec['sit_manual'] / keep,
                      'non_desk_share_of_human_time': keep,
                      'humanoidable_share': sec['emp_humanoidable_k'] / sec['emp_all_k']})
robot.round(6).to_csv(os.path.join(OUT, 'activity_mix_robot_by_sector.csv'))   # read by the model: full precision
bad = robot[robot['humanoidable_share'] > robot['non_desk_share_of_human_time']]
print('Humanoidable share exceeds non-desk time in:', list(bad.index) or 'no sector')

# ---------------------------------------------------------------------------- EWCS 2024 check (EU, by sector)
# Eurofound's ten sector groups (assumed NACE mapping); EWCS reports the share of workers carrying or moving
# heavy loads 'frequently' / 'sometimes' (the dashboard does not document how the 7-step scale is grouped)
EWCS_GROUP = {'Agriculture': ['Agriculture, forestry and fishing'],
              'Industry': ['Mining and quarrying', 'Manufacturing', 'Electricity, gas, steam and air conditioning supply',
                           'Water supply; sewerage, waste management and remediation activities'],
              'Construction': ['Construction'],
              'Commerce and hospitality': ['Wholesale and retail trade; repair of motor vehicles and motorcycles',
                                           'Accommodation and food service activities'],
              'Transport': ['Transportation and storage'],
              'Financial services': ['Financial and insurance activities', 'Real estate activities'],
              'Public administration': ['Public administration and defence; compulsory social security'],
              'Education': ['Education'],
              'Health': ['Human health and social work activities'],
              'Other services': ['Information and communication', 'Professional, scientific and technical activities',
                                 'Administrative and support service activities', 'Arts, entertainment and recreation',
                                 'Other service activities', 'Activities of extraterritorial organisations and bodies']}
ew_file = os.path.join(D, 'ewcs2024_heavy_loads_by_sector_eu.csv')
if os.path.exists(ew_file):
    ew = pd.read_csv(ew_file).set_index('ewcs_sector')
    cmp_rows = []
    for gname, members in EWCS_GROUP.items():
        m = sec.loc[members]
        cmp_rows.append(dict(ewcs_sector=gname,
                             ewcs_frequently=ew.loc[gname, 'frequently'] / 100,
                             ewcs_freq_or_sometimes=(ew.loc[gname, 'frequently'] + ew.loc[gname, 'sometimes']) / 100,
                             load_time_all_workers=float(np.average(m['load_all_workers'], weights=m['emp_all_k'])),
                             load_time_humanoidable=float(np.average(m['load'], weights=m['emp_humanoidable_k']))))
    cmp = pd.DataFrame(cmp_rows).set_index('ewcs_sector')
    cmp.round(3).to_csv(os.path.join(OUT, 'activity_ewcs_check.csv'))
    rho = cmp[['ewcs_frequently', 'load_time_all_workers', 'load_time_humanoidable']].corr(method='spearman')
    print('\nEWCS 2024 check (EU):'); print(cmp.round(3).to_string())
    print('Spearman rank correlation with EWCS frequently: all workers %.2f, humanoidable %.2f' %
          (rho.loc['ewcs_frequently', 'load_time_all_workers'], rho.loc['ewcs_frequently', 'load_time_humanoidable']))
sec_out.to_csv(os.path.join(OUT, 'activity_mix_by_sector.csv'))
group_all.round(3).to_csv(os.path.join(OUT, 'activity_profile_by_isco_group.csv'))
pd.DataFrame(detail).round(3).to_csv(os.path.join(OUT, 'activity_sector_isco_weights.csv'), index=False)
occ.drop(columns=['isco']).assign(isco=occ['isco'].map(lambda l: ' '.join(sorted(set(l))))).round(3) \
   .to_csv(os.path.join(OUT, 'activity_profile_by_occupation.csv'), index=False)
hh.round(3).to_csv(os.path.join(OUT, 'activity_household_tasks.csv'))
pd.set_option('display.width', 220)
print('\nISCO major groups (US, all occupations):')
print(group_all[STATE + ['load 26-50 lb', 'us_jobs_m']].round(2).to_string())
print('\nSectors (share of working time):')
print(sec_out[STATE + ['load <=10 lb', 'load 11-25 lb', 'load 26-50 lb', 'load >50 lb', 'pace']].to_string())
print('\nHousehold tasks:')
print(hh[['socs', 'weight'] + STATE].round(2).to_string())
