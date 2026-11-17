"""Step 3 of the bounded probe: rest-history census of the equal-size bases of a distributed variant (frozen engine and classifier).
usage: probe_step3.py VARIANT"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, pickle, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import dist_systems as DS
E = DS.E; gc = DS.gc; H = DS.H; OUT = PT.w(H / 'census'); variant = sys.argv[1]; B = dict(np.load(H / f'bases_{variant}.npz')); UNITS = [u for u in B if u != 'MT12']
def chain(task):
    unit, js = task; full = DS.system(variant); sysm = gc.galerkin_rom(full, B[unit]); Q = sysm.Phi
    for j in js:
        path = OUT / variant / unit / f'rest_{j:02d}.pkl'
        if path.exists(): continue
        try: r, carry = E.census_record(sysm, Q, 'rest', j, E.initial(Q, 'rest', j))
        except RuntimeError as e: r, carry = {'type': 'DIV', 'A': E.GRID[j], 'j': j, 'ic': 'rest', 'err': str(e)}, None
        E.save(path, {'record': r, 'carry': carry, 'unit': unit, 'variant': variant})
    return task[0]
if __name__ == '__main__':
    n = len(E.GRID); jobs = [(u, list(range(max(0, j - 2), j + 1))) for j in range(n - 1, -1, -3) for u in UNITS]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as ex: print('done', len(list(ex.map(chain, jobs, chunksize=1))), flush=True)
