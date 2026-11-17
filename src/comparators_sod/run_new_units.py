"""Census records for the SOD comparator and the replacement bases, through the frozen engine (read-only import).
Five histories for SOD12 and the four replacement bases; rest history only for SOD9-SOD11 (dimension ladder).
Writes census/<unit>/<ic>_jj.pkl under this folder."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, pickle, json, numpy as np
from pathlib import Path
H = PT.PB / 'sod_comparator_2026-11-15'; ST = PT.PB / 'fix_exploration_2026-11-10/full_revised_study'
sys.path.insert(0, str(PT.ENGINE_CODE)); import engine as E; gc = E.gc
B = {**{k: v for k, v in np.load(H / 'sod_bases.npz').items() if k.startswith('SOD')}, **{k: v for k, v in np.load(H / 'hybrid_bases.npz').items() if k[0] in 'MU'}}
OUT = PT.w(H / 'census'); FIVE = ['SOD12', 'MDu40', 'MDu84', 'Um40', 'Um84']; REST = ['SOD9', 'SOD10', 'SOD11']; n = len(E.GRID)
def chain(task):
    unit, ic, js = task; full = E.model('FULL')[0]; rom = gc.galerkin_rom(full, B[unit]); Q = rom.Phi; carry = None
    for j in js:
        path = OUT / unit / f'{ic}_{j:02d}.pkl'
        if path.exists(): carry = pickle.load(open(path, 'rb'))['carry']; continue
        gc.wait_for_load(12.0)
        z0 = carry if ic in ('up', 'down') and carry is not None else E.initial(Q, ic, j)
        r, carry = E.census_record(rom, Q, ic, j, z0)
        E.save(path, {'record': r, 'carry': carry, 'unit': unit, 'protocol_hash': (ST / 'protocol.sha256').read_text().strip()})
        print(json.dumps({'unit': unit, 'ic': ic, 'j': j, 'type': r['type'], 's': round(r['wall'], 1)}), flush=True)
    return unit, ic, len(js)
if __name__ == '__main__':
    jobs = []
    for j in range(n - 1, -1, -4):                       # rest history first (the ladder needs it), high amplitudes first
        for u in FIVE + REST: jobs.append((u, 'rest', list(range(max(0, j - 3), j + 1))))
    for u in FIVE: jobs += [(u, 'up', list(range(n))), (u, 'down', list(range(n - 1, -1, -1)))]
    for j in range(n - 1, -1, -4):
        for u in FIVE:
            for ic in ('rand1', 'rand2'): jobs.append((u, ic, list(range(max(0, j - 3), j + 1))))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as ex: print('done', len(list(ex.map(chain, jobs, chunksize=1))), flush=True)
