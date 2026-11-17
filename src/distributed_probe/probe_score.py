"""Types by amplitude and rest-history agreement for a distributed variant. usage: probe_score.py VARIANT [UNITS...]"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, json, pickle, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import dist_systems as DS
E = DS.E; H = DS.H; variant = sys.argv[1]
load = lambda u: {r['j']: r for r in (pickle.load(open(p, 'rb'))['record'] for p in sorted((H / 'census' / variant / u).glob('rest_*.pkl')))}
F = load('FULL'); units = sys.argv[2:] or sorted(p.name for p in (H / 'census' / variant).iterdir() if p.name != 'FULL')
PER = lambda t: t.startswith('P'); out = {'variant': variant, 'n_full': len(F), 'full_types': {j: F[j]['type'] for j in sorted(F)}, 'units': {}}
print(variant, 'FULL', len(F), 'records; types:', ' '.join(F[j]['type'] for j in sorted(F)))
print('  full-model peak displacement norm at j = 10, 25, 40, 50:', [round(float(F[j].get('amp', np.nan)), 2) for j in (10, 25, 40, 50) if j in F])
for u in units:
    R = load(u); common = sorted(set(F) & set(R)); same = sum(F[j]['type'] == R[j]['type'] for j in common)
    hi = [j for j in common if E.GRID[j] >= 50]; fp = [j for j in hi if PER(F[j]['type'])]
    spur = [j for j in fp if not PER(R[j]['type'])]; miss = [j for j in hi if not PER(F[j]['type']) and PER(R[j]['type'])]
    out['units'][u] = dict(n=len(common), same_type=same, n_hi=len(hi), n_full_periodic_hi=len(fp), spurious_aperiodic=len(spur), spurious_at=[round(E.GRID[j], 1) for j in spur], full_aperiodic_hi=len(hi) - len(fp), missed_aperiodic=len(miss), types={j: R[j]['type'] for j in common})
    print(f"  {u:8s} {len(common)} records; same type {same}/{len(common)}; A>=50: full periodic {len(fp)}/{len(hi)}, spurious aperiodic {len(spur)} at {[round(E.GRID[j]) for j in spur]}, full aperiodic missed {len(miss)}/{len(hi) - len(fp)}")
    print('           types:', ' '.join(R[j]['type'] for j in common))
json.dump(out, open(PT.w(H / f'probe_{variant}.json'), 'w'), indent=1)
