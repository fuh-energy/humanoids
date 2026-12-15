"""Check the 2025 peak-load reference values against hourly load from the ENTSO-E Transparency Platform.

The paper compares the evening-peak addition with the 2025 coincident peak of ENTSO-E member TSOs, 445,038 MW
on 14 January 2025, 18:00-19:00 UTC (ENTSO-E Statistical Factsheet 2025). That perimeter excludes Great Britain
and Malta but includes Switzerland, Albania, Montenegro, Moldova and Kosovo; without these five, the 30 study
countries that are ENTSO-E members account for 431.4 GW. This script downloads actual total load for 2025
(document type A65, process type A16) for every country, and reports:
  - each country's annual energy, annual peak and its load in the factsheet hour;
  - the coincident peak (value and hour) of the factsheet perimeter and of the 30 study countries;
  - the comparison with the values used in the model (src/humanoid_figures_analysis.py).

Usage (from the repository root):
    pip install entsoe-py
    set ENTSOE_API_KEY=...            (Windows; export ENTSOE_API_KEY=... on Linux/macOS)
    python src/check_entsoe_peak_2025.py
Options: --api-key KEY, --year 2025, --refresh (download again instead of using the cache in data/entsoe/).

Outputs: data/entsoe/load_<year>_<code>.csv (cache, MW, UTC), results/entsoe_check/hourly_load_<year>_utc.csv,
results/entsoe_check/country_summary_<year>.csv and the printed comparison (also in summary_<year>.txt).
Note: the Transparency Platform's actual total load is not always identical to the load the factsheet reports
(different representativeness and later data revisions), so differences of a few per cent are expected.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# 30 study countries that are ENTSO-E members (study region without the United Kingdom and Malta)
STUDY_MEMBERS = {
    'Austria': 'AT', 'Belgium': 'BE', 'Bulgaria': 'BG', 'Croatia': 'HR', 'Cyprus': 'CY', 'Czechia': 'CZ',
    'Denmark': 'DK', 'Estonia': 'EE', 'Finland': 'FI', 'France': 'FR', 'Germany': 'DE', 'Greece': 'GR',
    'Hungary': 'HU', 'Ireland': 'IE', 'Italy': 'IT', 'Latvia': 'LV', 'Lithuania': 'LT', 'Luxembourg': 'LU',
    'Netherlands': 'NL', 'Poland': 'PL', 'Portugal': 'PT', 'Romania': 'RO', 'Slovakia': 'SK', 'Slovenia': 'SI',
    'Spain': 'ES', 'Sweden': 'SE', 'Norway': 'NO', 'Serbia': 'RS', 'Bosnia and Herzegovina': 'BA',
    'North Macedonia': 'MK'}
# members outside the study region that are part of the factsheet perimeter
OTHER_MEMBERS = {'Switzerland': 'CH', 'Albania': 'AL', 'Montenegro': 'ME', 'Moldova': 'MD', 'Kosovo': 'XK'}
# study countries outside the factsheet perimeter (queried for information only)
OUTSIDE = {'United Kingdom': 'GB', 'Malta': 'MT'}

# values used in the model and the paper
FACTSHEET_PEAK_MW = 445038
FACTSHEET_HOUR_UTC = pd.Timestamp('2025-01-14 18:00', tz='UTC')
MODEL_NOT_STUDIED_MW = {'Switzerland': 9496, 'Albania': 1527, 'Montenegro': 517, 'Moldova': 837, 'Kosovo': 1301}
MODEL_STUDY_PEAK_GW = 431.4


def fetch(client, code, year, cache, refresh):
    """Hourly actual total load (MW, UTC index) for one area, from the cache or the API."""
    f = cache / f'load_{year}_{code}.csv'
    if f.exists() and not refresh:
        s = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:, 0]
        s.index = pd.to_datetime(s.index, utc=True)
        return s
    from entsoe.exceptions import NoMatchingDataError
    start = pd.Timestamp(f'{year}-01-01', tz='UTC')         # the API returns UTC; at most one year per request
    end = pd.Timestamp(f'{year + 1}-01-01', tz='UTC')
    for attempt in range(3):
        try:
            try:                     # one request for the whole year (the pandas client splits it into 12 months)
                from entsoe import EntsoeRawClient
                from entsoe.parsers import parse_loads
                df = parse_loads(EntsoeRawClient(api_key=client.api_key).query_load(code, start=start, end=end),
                                 process_type='A16')
            except NoMatchingDataError:
                raise
            except Exception:
                df = client.query_load(code, start=start, end=end)
            break
        except NoMatchingDataError:
            print(f'  {code}: no data on the Transparency Platform')
            return None
        except Exception as e:                                # network errors, rate limits
            if attempt == 2:
                print(f'  {code}: failed ({type(e).__name__}: {e})')
                return None
            time.sleep(10 * (attempt + 1))
    s = (df['Actual Load'] if isinstance(df, pd.DataFrame) else df).astype(float)
    s.index = s.index.tz_convert('UTC')
    s = s[~s.index.duplicated()]
    # hourly mean, labelled by the start of the hour (18:00 = 18:00-19:00 UTC); 15- and 30-min data averaged
    s = s.resample('h').mean()
    s = s[(s.index >= pd.Timestamp(f'{year}-01-01', tz='UTC')) & (s.index < pd.Timestamp(f'{year + 1}-01-01', tz='UTC'))]
    s.name = code
    s.to_csv(f)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--api-key', default=os.environ.get('ENTSOE_API_KEY'))
    ap.add_argument('--year', type=int, default=2025)
    ap.add_argument('--refresh', action='store_true')
    a = ap.parse_args()
    if not a.api_key:
        sys.exit('No API key: pass --api-key or set the environment variable ENTSOE_API_KEY.')
    # Windows cmd keeps quotes as part of the value (set ENTSOE_API_KEY="..."), which makes the token invalid
    key = a.api_key.strip().strip('"').strip("'").strip()
    from entsoe import EntsoePandasClient
    client = EntsoePandasClient(api_key=key)
    try:                                       # one short request first, so a bad key fails at once
        client.query_load('AT', start=pd.Timestamp('2025-01-14 00:00', tz='UTC'), end=pd.Timestamp('2025-01-14 03:00', tz='UTC'))
    except Exception as e:
        if type(e).__name__ != 'NoMatchingDataError':
            sys.exit(f'Test request failed ({type(e).__name__}: {e}).\nCheck the API key (without quotes) and that '
                     'the Transparency Platform is reachable, then run the script again.')
    cache = ROOT / 'data' / 'entsoe'; cache.mkdir(parents=True, exist_ok=True)
    out = ROOT / 'results' / 'entsoe_check'; out.mkdir(parents=True, exist_ok=True)

    groups = {**{c: ('study member', k) for c, k in STUDY_MEMBERS.items()},
              **{c: ('other member', k) for c, k in OTHER_MEMBERS.items()},
              **{c: ('outside perimeter', k) for c, k in OUTSIDE.items()}}
    series = {}
    for country, (grp, code) in groups.items():
        print(f'{country} ({code})', flush=True)
        s = fetch(client, code, a.year, cache, a.refresh)
        if s is not None:
            series[country] = s
    hourly = pd.DataFrame(series)
    hourly.to_csv(out / f'hourly_load_{a.year}_utc.csv', float_format='%.1f')

    hour = FACTSHEET_HOUR_UTC if a.year == 2025 else None
    rows = []
    for country, (grp, code) in groups.items():
        s = hourly.get(country)
        if s is None:
            rows.append({'country': country, 'code': code, 'group': grp, 'missing_hours': len(hourly)}); continue
        rows.append({'country': country, 'code': code, 'group': grp,
                     'energy_TWh': s.sum() / 1e6, 'missing_hours': int(s.isna().sum()),
                     'peak_MW': s.max(), 'peak_hour_utc': s.idxmax(),
                     'load_at_factsheet_hour_MW': s.get(hour, np.nan) if hour is not None else np.nan})
    summ = pd.DataFrame(rows)
    summ.to_csv(out / f'country_summary_{a.year}.csv', index=False, float_format='%.3f')

    lines = []
    def say(x=''):
        print(x); lines.append(x)
    def coincident(countries, label):
        cols = [c for c in countries if c in hourly]
        missing = [c for c in countries if c not in hourly]
        tot = hourly[cols].interpolate(limit=3, limit_area='inside').sum(axis=1, min_count=len(cols))
        say(f'{label}: {len(cols)} of {len(countries)} countries' + (f' (no data: {", ".join(missing)})' if missing else ''))
        if tot.notna().any():
            say(f'  coincident peak {tot.max():,.0f} MW at {tot.idxmax():%Y-%m-%d %H:%M} UTC')
        if hour is not None and hour in tot.index:
            say(f'  load at {hour:%Y-%m-%d %H:%M} UTC (factsheet hour): {tot[hour]:,.0f} MW')
        return tot
    say(f'ENTSO-E Transparency Platform, actual total load {a.year} (hourly means, UTC)')
    say()
    tot_fs = coincident(list(STUDY_MEMBERS) + list(OTHER_MEMBERS), 'Factsheet perimeter (30 study countries + CH, AL, ME, MD, XK)')
    if hour is not None and hour in tot_fs.index:
        say(f'  factsheet value {FACTSHEET_PEAK_MW:,} MW -> difference {100 * (tot_fs[hour] / FACTSHEET_PEAK_MW - 1):+.1f}%')
    say()
    tot_st = coincident(list(STUDY_MEMBERS), '30 study countries that are ENTSO-E members')
    if hour is not None and hour in tot_st.index:
        say(f'  model value {MODEL_STUDY_PEAK_GW:.1f} GW -> difference {100 * (tot_st[hour] / 1e3 / MODEL_STUDY_PEAK_GW - 1):+.1f}%')
    say()
    if hour is not None:
        say('Members outside the study region at the factsheet hour (model value used to derive 431.4 GW):')
        for c, v in MODEL_NOT_STUDIED_MW.items():
            x = hourly[c].get(hour, np.nan) if c in hourly else np.nan
            say(f'  {c:12s} {x:8,.0f} MW   model {v:6,} MW')
    gaps = summ[summ['missing_hours'] > 0.01 * len(hourly)]
    if len(gaps):
        say(); say('Countries with more than 1% missing hours: ' + ', '.join(f'{r.country} ({r.missing_hours} h)' for r in gaps.itertuples()))
    (out / f'summary_{a.year}.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
