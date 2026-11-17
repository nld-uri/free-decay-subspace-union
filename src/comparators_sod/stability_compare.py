"""Linear stability of period-one solutions along all continued traces: on a fine amplitude grid, does a linearly
stable P1 solution exist for the full model and for each reduced model? Counts agreement and the two kinds of
disagreement, and lists the first loss of stability on the main trace with its Floquet-multiplier type."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import pickle, json, numpy as np
from pathlib import Path
H = PT.PB / 'sod_comparator_2026-11-15'; OLD = PT.PB / 'bundle_svd_check_2026-11-12/shadow_study/results/continuation'; NEW = H / 'shadow_swaps/results/continuation'
SRC = {'FULL': OLD, 'MD12': OLD, 'MT12': OLD, 'POD12': OLD, 'U12a': OLD, 'MDu84': NEW, 'MDu40': NEW, 'SOD12': NEW}
def branches(u): return pickle.load(open(SRC[u] / u / 'continuation.pkl', 'rb'))['branches']
def stable_exists(brs, grid):
    ex = np.zeros(len(grid), bool); st = np.zeros(len(grid), bool)
    for b in brs:
        A = np.asarray(b['A'], float); s = np.asarray(b['stable'], bool)
        lo, hi = np.minimum(A[:-1], A[1:]), np.maximum(A[:-1], A[1:])
        for i in range(len(lo)):
            m = (grid >= lo[i]) & (grid <= hi[i]); ex |= m
            if s[i] and s[i + 1]: st |= m
    return ex, st
B = {u: branches(u) for u in SRC if (SRC[u] / u / 'continuation.pkl').exists()}
top = min(max(float(np.max(b['A'])) for b in brs) for brs in B.values()); grid = np.geomspace(50., top, 600)
exF, stF = stable_exists(B['FULL'], grid); out = {'grid': [50., top, 600], 'full_stable_fraction': float(stF.mean()), 'units': {}}
print(f'grid 50..{top:.1f} (600 log-spaced amplitudes); full model has a stable P1 at {stF.mean():.3f} of them')
print(f"{'unit':6s} {'both stable':>11s} {'full only':>9s} {'ROM only':>8s} {'neither':>7s} {'agree':>6s} | first loss of stability on the main trace")
for u, brs in B.items():
    if u == 'FULL': continue
    ex, st = stable_exists(brs, grid); both = int((stF & st).sum()); fo = int((stF & ~st).sum()); ro = int((~stF & st).sum()); ne = int((~stF & ~st).sum())
    main = next(b for b in brs if b['start']['which'] == 'main'); ev = [e for e in main['events'] if e['A'] >= 0.08]
    s = np.asarray(main['stable'], bool); i0 = int(np.argmax(~s)) if (~s).any() else None
    first = dict(A=float(main['A'][i0]), max_mu=float(np.max(np.abs(main['mult'][i0])))) if i0 is not None else None
    fe = next((e for e in sorted(ev, key=lambda e: e['i']) if i0 is not None and e['i'] >= i0 - 2), None)
    out['units'][u] = dict(both=both, full_only=fo, rom_only=ro, neither=ne, agree=(both + ne) / len(grid), first_loss=first, first_event=(fe['kind'] if fe else None), n_events_main=len(ev), covered=float(ex.mean()))
    print(f"{u:6s} {both:11d} {fo:9d} {ro:8d} {ne:7d} {(both+ne)/len(grid):6.3f} | A = {first['A']:.3g} ({fe['kind'] if fe else '?'}), events on main trace {len(ev)}, grid covered {ex.mean():.2f}")
mF = next(b for b in B['FULL'] if b['start']['which'] == 'main'); s = np.asarray(mF['stable'], bool); i0 = int(np.argmax(~s)); print('FULL first loss of stability on main trace: A = %.3g' % mF['A'][i0], 'events on main', len(mF['events']))
json.dump(out, open(PT.w(H / 'stability_compare.json'), 'w'), indent=1)
