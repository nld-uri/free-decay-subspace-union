"""Five-history census records for the a priori comparator bases (KRY12a, KRY12b, SHB12), through the frozen engine (read-only import),
same protocol as the census of the other bases. Writes census/<unit>/<ic>_jj.pkl under this folder."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, pickle, json, numpy as np
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; ST = PT.PB / 'fix_exploration_2026-11-10/full_revised_study'
sys.path.insert(0, str(PT.ENGINE_CODE)); import engine as E; gc = E.gc
B = dict(np.load(H / 'apriori_bases.npz')); OUT = PT.w(H / 'census'); FIVE = ['KRY12a', 'KRY12b', 'SHB12']; n = len(E.GRID)
def chain(task):
    unit, ic, js = task; full = E.model('FULL')[0]; rom = gc.galerkin_rom(full, B[unit]); Q = rom.Phi; carry = None
    for j in js:
        path = OUT / unit / f'{ic}_{j:02d}.pkl'
        if path.exists(): carry = pickle.load(open(path, 'rb'))['carry']; continue
        gc.wait_for_load(12.0)
        z0 = carry if ic in ('up', 'down') and carry is not None else E.initial(Q, ic, j)
        r, carry = E.census_record(rom, Q, ic, j, z0)
        E.save(path, {'record': r, 'carry': carry, 'unit': unit, 'protocol_hash': (ST / 'protocol.sha256').read_text().strip()})
    return unit, ic, len(js)
if __name__ == '__main__':
    jobs = []
    for j in range(n - 1, -1, -4):
        for u in FIVE: jobs.append((u, 'rest', list(range(max(0, j - 3), j + 1))))
    for u in FIVE: jobs += [(u, 'up', list(range(n))), (u, 'down', list(range(n - 1, -1, -1)))]
    for j in range(n - 1, -1, -4):
        for u in FIVE:
            for ic in ('rand1', 'rand2'): jobs.append((u, ic, list(range(max(0, j - 3), j + 1))))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as ex: print('done', len(list(ex.map(chain, jobs, chunksize=1))), flush=True)
