"""Time-use-based charging profiles for household robots.

For each country, a representative household robot follows the daily rhythm of that country's households,
taken from the Harmonised European Time Use Surveys (HETUS): the share of people doing household and family
care, and the share in personal care (mostly sleep at night), in each 10-minute slot (Eurostat tables
tus_20startime, 2020 wave, and tus_00startime, 2000 and 2010 waves).

Robot day (fleet average, per 10-minute slot t)
  active      a(t) = A * hc(t) / sum(hc) * 6            A = active hours per day from the model
  idle-ready  i(t) = I * home(t) / sum(home) * 6        I = idle-mode hours from the model, spread like eating,
                                                        leisure and TV time
  asleep      s(t) = 1 - a(t) - i(t)
  battery-side energy per slot e(t) = (a P_act + i P_idle + s P_sleep) / 6, daily grid energy E = sum(e) / eta

Charging rules (all replenish the same daily energy E; P = charger power). In the once-a-day rules (after_work,
bedtime, managed, managed_midday), the robot stands on its dock outside housework: idle-ready and asleep draw comes
from the grid as it occurs, and the session recharges the energy used for housework, E_work = sum(a P_act) / 6 / eta
(dock_split). A 2.3 kWh pack then needs to hold only the housework energy. A robot in a session draws at most P from
the grid: the charger also supplies its dock draw, so P minus the dock draw goes to the battery.
  'after_work'  one session per day for E_work, starting when the household's evening housework ends
                (distribution: the decline of hc(t) after its evening maximum). Highest overlap with the peak.
  'top_up'      robots return to the dock after each task and recharge what they used, like robot vacuum
                cleaners and the 1X NEO; charging follows energy use with a short lag (fluid model, robots
                can charge whenever they are not active).
  'bedtime'     one session per day for E_work, starting when the household goes to bed
                (distribution: the rise of the personal-care share in the evening).
  'managed'     E_work spread evenly over 23:00-06:00 local time.
  'managed_midday'  E_work spread over 10:00-16:00 local time, in proportion to the share of robots not doing
                housework (a solar-following window for a system with high solar shares; sensitivity case).

Results are per country in local time; they are shifted to UTC with winter offsets to obtain the load at the
coincident European evening peak (18:00-19:00 UTC, i.e. 19:00-20:00 CET).
"""
import gzip

import numpy as np
import pandas as pd

SLOTS = 144                       # 10-minute slots, index 0 = 00:00-00:09 local time
DT = 1 / 6                        # hours per slot
HC = 'household'
PC = 'personal'
HOME = 'home'

# Activity labels in the two waves (ACL 2000 and ACL 2018)
LABELS = {
    'Household and family care and related travel': HC,
    'Household and family care and related travel and making handicraft products': HC,
    'Personal care except eating': PC,
    'Eating': 'eating',
    'Leisure, social and associative life except TV and video': 'leisure',
    'Leisure, social and associative life except making handicraft products and TV and video': 'leisure',
    'Television and video': 'tv',
    'Watching TV, video or DVD': 'tv',
    'Employment and study': 'work',          # paid work (and study): used for single-shift commercial robots
    'Work and study': 'work',
}

# Countries without a time-of-day table: average of neighbouring countries with similar daily rhythms
PROXY = {
    'Cyprus': ['Greece'], 'Malta': ['Italy'], 'Portugal': ['Spain'], 'Ireland': ['United Kingdom'],
    'Czechia': ['Austria', 'Hungary', 'Poland'], 'Slovakia': ['Austria', 'Hungary', 'Poland'],
    'Denmark': ['Germany', 'Netherlands', 'Norway'], 'Sweden': ['Finland', 'Norway'],
    'Bosnia and Herzegovina': ['Croatia', 'Serbia'], 'North Macedonia': ['Bulgaria', 'Serbia'],
}

# Winter offset from UTC (the reference peak is in January)
UTC_OFFSET = {c: 1 for c in (
    'Austria', 'Belgium', 'Croatia', 'Czechia', 'Denmark', 'France', 'Germany', 'Hungary', 'Italy', 'Luxembourg',
    'Malta', 'Netherlands', 'Poland', 'Slovakia', 'Slovenia', 'Spain', 'Sweden', 'Norway', 'Serbia',
    'Bosnia and Herzegovina', 'North Macedonia')}
UTC_OFFSET.update({c: 0 for c in ('United Kingdom', 'Ireland', 'Portugal')})
UTC_OFFSET.update({c: 2 for c in ('Bulgaria', 'Cyprus', 'Estonia', 'Finland', 'Greece', 'Latvia', 'Lithuania', 'Romania')})

PEAK_UTC = (18, 19)               # coincident peak of ENTSO-E member TSOs, 14 Jan 2025, 18:00-19:00 UTC


def _slot(label):
    """'From 19:20 to 19:29' -> slot index 116."""
    hh, mm = label[5:10].split(':')
    return int(hh) * 6 + int(mm) // 10


def load_tempograms(file_2000_2010, file_2020):
    """Participation rates (share of people, 0-1) by country and activity group, 144 slots from 00:00.

    Uses the 2020 wave where available, otherwise 2010, otherwise 2000. Returns (curves, wave) where
    curves[country][group] is an array of length 144 and wave[country] the survey wave used."""
    rows = []
    # 2020 wave: SDMX-CSV ("linear") download of tus_20startime
    with gzip.open(file_2020, 'rt', encoding='utf-8') if str(file_2020).endswith('.gz') else open(file_2020, encoding='utf-8') as f:
        d20 = pd.read_csv(f)
    d20 = d20[(d20['sex'] == 'Total') & d20['startime'].str.startswith('From')]
    for r in d20.itertuples():
        if r.acl18 in LABELS:
            rows.append((r.geo, 2020, LABELS[r.acl18], _slot(r.startime), r.OBS_VALUE))
    # 2000 and 2010 waves: spreadsheet download of tus_00startime (one sheet per sex x country x year)
    import openpyxl
    wb = openpyxl.load_workbook(file_2000_2010, read_only=False, data_only=True)
    for ws in wb.worksheets[1:]:
        vals = list(ws.iter_rows(values_only=True))
        meta = {str(v[0]): v[2] for v in vals[4:9] if v and v[0]}
        if meta.get('Sex') != 'Total':
            continue
        geo, year, hdr = meta['Geopolitical entity (reporting)'], int(meta['Time']), vals[10]
        for v in vals[12:]:
            if not v or not str(v[0]).startswith('From'):
                continue
            for j, h in enumerate(hdr):
                if j and h in LABELS:
                    try:
                        rows.append((geo, year, LABELS[h], _slot(v[0]), float(v[j])))
                    except (TypeError, ValueError):
                        pass
    df = pd.DataFrame(rows, columns=['geo', 'year', 'group', 'slot', 'val'])
    curves, wave = {}, {}
    for geo, g in df.groupby('geo'):
        complete = [y for y, gy in g.groupby('year') if gy[gy['group'] == HC]['val'].notna().sum() == SLOTS]
        if not complete:
            continue
        y = max(complete)
        gy = g[g['year'] == y]
        cur = {}
        for grp, gg in gy.groupby('group'):
            a = np.full(SLOTS, np.nan)
            a[gg['slot'].values] = gg['val'].values / 100
            cur[grp] = a
        cur[HOME] = cur['eating'] + cur['leisure'] + cur['tv']
        curves[geo], wave[geo] = cur, y
    return curves, wave


def curves_for(country, curves, wave):
    """Curves for a study country, using PROXY averages where the country has no table."""
    if country in curves:
        return curves[country], str(wave[country])
    src = PROXY[country]
    keys = curves[src[0]].keys()
    return {k: np.mean([curves[s][k] for s in src], axis=0) for k in keys}, 'proxy: ' + ', '.join(src)


def _from_evening(x, start_h):
    """Reorder a 144-slot array so that it starts at start_h (to follow evening transitions past midnight)."""
    k = int(start_h * 6)
    return np.r_[x[k:], x[:k]], k


def end_of_work_distribution(hc):
    """Share of robots finishing their last task of the day, by slot: the decline of household care after
    its evening maximum (searched 15:00-22:00), up to 03:00."""
    x, k = _from_evening(hc, 15)                  # 15:00 ... 14:50
    i_max = int(np.argmax(x[:7 * 6]))             # evening maximum between 15:00 and 22:00
    dec = np.zeros_like(x)
    seg = x[i_max:12 * 6]                         # until 03:00
    dec[i_max + 1:12 * 6] = np.clip(-np.diff(seg), 0, None)
    dec = np.roll(dec, k)
    return dec / dec.sum()


def bedtime_distribution(pc):
    """Share of households going to bed, by slot: the rise in personal care (mostly sleep) 19:00-03:00."""
    x, k = _from_evening(pc, 19)
    inc = np.zeros_like(x)
    inc[1:8 * 6] = np.clip(np.diff(x[:8 * 6]), 0, None)
    inc = np.roll(inc, k)
    return inc / inc.sum()


def robot_day(cur, active_h, idle_h, p_act, p_idle, p_sleep):
    """Fleet-average state shares per slot and battery-side energy per slot (kWh)."""
    a = active_h * cur[HC] / (cur[HC].sum() * DT)
    if (a > 1).any():
        raise ValueError('active share exceeds 1 in some slot')
    i = idle_h * cur[HOME] / (cur[HOME].sum() * DT)
    # With many idle-ready hours, active + idle-ready can exceed 1 in busy evening slots: move the excess
    # idle-ready time to slots with room, in proportion to the room and to the time people spend at home.
    for _ in range(50):
        over = np.clip(a + i - 1, 0, None)
        if over.sum() < 1e-12:
            break
        i = i - over
        room = np.clip(1 - a - i, 0, None) * cur[HOME]
        i = i + over.sum() * room / room.sum()
    s = 1 - a - i
    if (s < -1e-9).any():
        raise ValueError('active + idle-ready shares exceed 1 in some slot')
    s = np.clip(s, 0, None)
    e = (a * p_act + i * p_idle + s * p_sleep) * DT
    return a, e


def session_share(start_dist, energy_grid, p_chg, dock=None):
    """Share of robots in a charging session in each slot, when each robot recharges energy_grid kWh (grid side) in one
    session per day starting at the beginning of a slot drawn from start_dist. A robot in a session draws p_chg from the
    grid, of which its dock draw (kW per slot; idle mode or switched off) takes `dock`, so p_chg - dock charges the
    battery and the session lasts until that adds up to energy_grid."""
    rate = p_chg - (np.zeros(SLOTS) if dock is None else np.asarray(dock, float))   # kW to the battery's charging
    if (rate <= 0).any():
        raise ValueError('dock draw exceeds the charger power')
    n = int(np.ceil(energy_grid / (rate.min() * DT))) + 1             # longest session in slots
    k = np.flatnonzero(start_dist > 0)
    t = k[:, None] + np.arange(n)[None, :]                             # slots of each session (unwrapped)
    r = rate[t % SLOTS] * DT                                           # kWh charged per full slot
    before = np.cumsum(r, axis=1) - r                                  # kWh charged before each slot
    frac = np.clip((energy_grid - before) / r, 0, 1)                   # share of each slot spent charging
    return np.bincount((t % SLOTS).ravel(), weights=(start_dist[k][:, None] * frac).ravel(), minlength=SLOTS)


def _sessions(start_dist, energy_grid, p_chg, dock=None):
    """Grid load per robot (kW per slot) of the sessions above the dock draw: share in a session x (p_chg - dock)."""
    rate = p_chg - (0.0 if dock is None else np.asarray(dock, float))
    return session_share(start_dist, energy_grid, p_chg, dock) * rate


def _top_up(a, e, eta, p_chg, days=5):
    """Fluid model: robots recharge whenever they are not active, at up to p_chg (grid side)."""
    deficit, load = 0.0, np.zeros(SLOTS)
    for _ in range(days):                         # repeat days until the deficit cycle is periodic
        for t in range(SLOTS):
            need = deficit + e[t]
            cap = p_chg * eta * (1 - a[t]) * DT
            c = min(need, cap)
            deficit = need - c
            load[t] = c / eta / DT
    return load


def managed_profile(energy_grid):
    w = np.zeros(SLOTS)
    w[23 * 6:] = 1
    w[:6 * 6] = 1
    return energy_grid * w / (w.sum() * DT)


MIDDAY = (10, 16)                 # local hours of the midday window
NIGHT = (23, 6)                   # local hours of the night window (wraps midnight)


def _window(start_h, end_h):
    w = np.zeros(SLOTS)
    if start_h < end_h:
        w[start_h * 6:end_h * 6] = 1
    else:
        w[start_h * 6:] = 1
        w[:end_h * 6] = 1
    return w


def managed_midday_profile(energy_grid, a, p_chg, dock=0.0):
    """Charging spread over the midday window, only by robots not doing housework (share 1 - a(t)); with their dock
    draw, a robot charging draws at most p_chg."""
    w = _window(*MIDDAY) * np.clip(1 - a, 0, None)
    load = energy_grid * w / (w.sum() * DT)
    if (load + dock > p_chg * np.clip(1 - a, 0, None) + 1e-9).any():
        raise ValueError('midday window too short for the charger power')
    return load


def dock_split(a, e, p_act, eta):
    """Once-a-day charging rules: outside housework the robot stands on its dock. Returns the energy a session
    recharges (housework, kWh from the grid) and the dock draw of idle-ready and asleep time (kW per slot, grid side),
    which comes from the grid as it occurs. Together they equal the daily grid energy."""
    e_work = a * p_act * DT
    return float(e_work.sum() / eta), (e - e_work) / eta / DT


def battery_between_windows(e, start_h, end_h):
    """Battery-side energy (kWh) a robot uses outside a charging window, which its pack must hold if it charges only
    in the window (while docked in the window, it draws its consumption from the charger)."""
    return float((e * (1 - _window(start_h, end_h))).sum())


def country_profiles(cur, active_h, idle_h, p_act, p_idle, p_sleep, eta, p_chg):
    """Grid load per household robot (kW, 144 slots, local time) for each charging rule."""
    a, e = robot_day(cur, active_h, idle_h, p_act, p_idle, p_sleep)
    energy_grid = e.sum() / eta
    e_work, dock = dock_split(a, e, p_act, eta)   # once-a-day rules: housework recharged in the session, rest from the dock
    prof = {
        'after_work': _sessions(end_of_work_distribution(cur[HC]), e_work, p_chg, dock) + dock,
        'top_up': _top_up(a, e, eta, p_chg),
        'bedtime': _sessions(bedtime_distribution(cur[PC]), e_work, p_chg, dock) + dock,
        'managed': managed_profile(e_work) + dock,
    }
    try:                                          # skipped if the charger is too slow for the midday window
        prof['managed_midday'] = managed_midday_profile(e_work, a, p_chg, dock) + dock
    except ValueError:
        pass
    for k, v in prof.items():                     # every rule replenishes the same daily energy
        assert abs(v.sum() * DT - energy_grid) < 1e-6 * max(1, energy_grid), k
    return prof, energy_grid


def commercial_single_shift(work, e_day_grid, last_grid, p_chg, rule, share_working=5 / 7):
    """Grid load (kW, 144 slots, local time) of the average single-shift commercial robot on a given day.

    The robot works when people work: the share of people at paid work (HETUS) in each slot. Robots that work that
    day (share_working: 5/7 on an average day, close to 1 on a working day) recharge their last pack, last_grid kWh
    from the grid, either in one session when work ends ('end_of_workday', distributed as the decline in paid work
    after 15:00) or evenly between 23:00 and 06:00 ('managed'); the rest of the day's energy e_day_grid is recharged
    during working time, in proportion to the share of people at work."""
    last = min(last_grid * share_working, e_day_grid)
    day = (e_day_grid - last) * work / (work.sum() * DT)
    if rule == 'end_of_workday':
        tail = _sessions(end_of_work_distribution(work), last_grid, p_chg) * last / last_grid
    elif rule == 'managed':
        tail = managed_profile(last)
    else:
        raise ValueError(rule)
    out = day + tail
    assert abs(out.sum() * DT - e_day_grid) < 1e-6 * max(1, e_day_grid)
    return out


def to_utc(x, country):
    """Shift a local-time 144-slot array to UTC."""
    return np.roll(x, -UTC_OFFSET[country] * 6)


def median_time(dist):
    """Clock time (HH:MM) by which half of the distribution has occurred, counted from 15:00."""
    x, k = _from_evening(dist, 15)
    i = int(np.searchsorted(np.cumsum(x), 0.5))
    slot = (i + k) % SLOTS
    return f'{slot // 6:02d}:{(slot % 6) * 10:02d}'
