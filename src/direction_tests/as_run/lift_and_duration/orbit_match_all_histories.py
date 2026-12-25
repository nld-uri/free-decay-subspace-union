"""Descriptive (not predeclared): for every periodic lift, relative distance of its Newton orbit point to the
nearest strobe point of the full-model census orbit of EACH of the five histories at that amplitude.
Writes orbit_match.csv.  Reads stored files only; full-census orbit points by gc.flow_map (rtol 1e-11)."""
import csv, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import lift_engine as L
H = Path(__file__).resolve().parents[1]; E, gc = L.E, L.gc
FD = L.PB/'bundle_svd_check_2026-11-12/shadow_study/results/census/FULL'
ICS = ['rest', 'down', 'up', 'rand1', 'rand2']; full = E.model('FULL')[0]; cache = {}
def orbit(j, ic):
    if (j, ic) not in cache:
        r = pickle.load(open(FD/f'{ic}_{j:02d}.pkl', 'rb'))['record']
        if not (r['type'].startswith('P')): cache[(j, ic)] = (r['type'], None)
        else:
            pts = [np.asarray(r['z_end'], float)]
            for _ in range(int(r['type'][1:]) - 1): pts.append(gc.flow_map(full, pts[-1], E.GRID[j], E.OM, 1, False, 1e-11, 1e-13)[0])
            cache[(j, ic)] = (r['type'], np.array(pts))
    return cache[(j, ic)]
out = []
for x in csv.DictReader(open(H/'lift_records.csv')):
    if x['lift_periodic'] != '1': continue
    rec = pickle.load(open(H/'results/lift'/f"{int(x['idx']):03d}.pkl", 'rb'))['record']; j = int(x['j'])
    row = dict(idx=x['idx'], basis=x['basis'], j=j, A=x['A'], ic=x['ic'], lift_type=x['lift_type'])
    best = (np.inf, '')
    for ic in ICS:
        t, P = orbit(j, ic)
        d = np.nan if P is None else float((np.linalg.norm(P - rec['z_end'], axis=1) / np.linalg.norm(P, axis=1)).min())
        row[f'full_{ic}_type'] = t; row[f'dist_full_{ic}'] = d
        if P is not None and t == x['lift_type'] and d < best[0]: best = (d, ic)
    row['nearest_same_period_history'] = best[1]; row['nearest_dist'] = best[0]
    row['matches_some_full_census_orbit'] = int(best[0] < 1e-3)
    out.append(row)
with open(H/'orbit_match.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print(len(out), sum(r['matches_some_full_census_orbit'] for r in out))
for r in out:
    if not r['matches_some_full_census_orbit']: print(r['idx'], r['basis'], r['A'], r['ic'], r['lift_type'], r['nearest_dist'])
