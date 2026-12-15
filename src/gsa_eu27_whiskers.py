"""EU-27 2050 demand for every stored Monte Carlo draw of the global sensitivity analysis.

Adds the column demand_2050_eu27_twh to results/gsa/monte_carlo_<scenario>.csv; Fig. 3b uses its 5th-95th
percentiles as the humanoid whiskers (EU-27). Run after src/global_sensitivity.py (about 6 min with 2 workers):
    python src/gsa_eu27_whiskers.py
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)
import global_sensitivity as G  # noqa: E402


def ev(xv):
    x, P, R, sc = G._setup_and_run(xv)
    M = G.S['M']; i = G.S['i50']
    return sum(R[c][sc]['ind_twh'][i] + R[c][sc]['res_twh'][i] for c in M['EU27'])


if __name__ == '__main__':
    workers = max(1, os.cpu_count() or 2)
    with Pool(workers, initializer=G.load) as pool:
        for sc in ('low', 'medium', 'high'):
            f = ROOT / 'results' / 'gsa' / f'monte_carlo_{sc}.csv'
            df = pd.read_csv(f)
            y = np.array(pool.map(ev, list(df[G.NAMES].to_numpy()), chunksize=64))
            df['demand_2050_eu27_twh'] = y
            df.to_csv(f, index=False, float_format='%.6g')
            print(sc, 'EU-27 2050, P5/P25/P50/P75/P95 (TWh):', np.percentile(y, [5, 25, 50, 75, 95]).round(1).tolist(), flush=True)
