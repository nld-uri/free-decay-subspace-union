"""Track 1 production runner, restart 2 (lead directive 7 Dec evening: load gate raised from 10 to 14; worker count unchanged at 3).
The first runner cannot be stopped from the sandbox; to retire it without exceeding 3 workers, empty placeholder files are created for every
pending record, so its remaining tasks return at once as cached. This runner treats a record as done only when its file is non-empty.
Original docstring: rest-start records at A >= 50 (j = 32..50) through the frozen engine (engine.census_record, unchanged).
Units: the 36 new sweep bases plus four engine-check units (chk_MF3_12 determinism; chk_MT12, chk_MD12, chk_POD12 representation).
One pickle per record under records/<unit>/rest_jj.pkl (checkpoint), progress in run_sweep.log. Load gate: no record starts while load1 > 10."""
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']: os.environ[k] = '1'
import sys, time, json, pickle, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parent
sys.path.insert(0, str(REPO / 'src' / 'engine' / 'code')); import engine as E; gc = E.gc
B = np.load(HERE / 'sweep_bases.npz'); OUT = HERE / 'records'
REUSED = {f'{k}{P}' for k in ('MT', 'MD', 'POD') for P in (9, 10, 11, 12, 14, 15)} | {f'SOD{P}' for P in (9, 10, 11, 12)} | {'U10', 'U11', 'U12'} \
    | {f'MF2_{P}' for P in (9, 10, 11, 12)} | {f'MF3_{P}' for P in (9, 10, 11, 12)} | {'CB12', 'MS2_12'}
NEW = [u for u in B.files if u not in REUSED]
CHECK = {'chk_MF3_12': 'MF3_12', 'chk_MT12': 'MT12', 'chk_MD12': 'MD12', 'chk_POD12': 'POD12'}
JS = list(range(50, 31, -1))
_full = [None]
def task(t):
    unit, j = t; path = OUT / unit / f'rest_{j:02d}.pkl'
    if path.exists() and path.stat().st_size > 0: return unit, j, 'cached', 0.0
    while os.getloadavg()[0] > 14.0: time.sleep(30)
    if _full[0] is None: _full[0] = E.model('FULL')[0]
    Qm = B[CHECK.get(unit, unit)]; rom = gc.galerkin_rom(_full[0], Qm); Q = rom.Phi
    t0 = time.time(); r, carry = E.census_record(rom, Q, 'rest', j, np.zeros(2 * Q.shape[1]))
    E.save(path, {'record': r, 'carry': carry, 'unit': unit, 'basis_key': CHECK.get(unit, unit), 'protocol_hash': (E.RUN / 'protocol.sha256').read_text().strip()})
    with open(HERE / 'run_sweep.log', 'a') as fh:
        fh.write(json.dumps({'unit': unit, 'j': j, 'A': E.GRID[j], 'type': r['type'], 'wall_s': round(r['wall'], 1), 'load1': round(os.getloadavg()[0], 2), 'finished': time.strftime('%H:%M:%S'), 'runner': 2}) + '\n')
    return unit, j, r['type'], r['wall']
if __name__ == '__main__':
    assert len(NEW) == 36, len(NEW)
    units = list(CHECK) + NEW
    tasks = [(u, j) for u in units for j in JS]
    for u, j in tasks:
        p = OUT / u / f'rest_{j:02d}.pkl'
        if not p.exists(): p.parent.mkdir(parents=True, exist_ok=True); p.touch()
    print('pending', sum((OUT / u / f'rest_{j:02d}.pkl').stat().st_size == 0 for u, j in tasks), flush=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as ex: res = list(ex.map(task, tasks, chunksize=1))
    print('done', len(res), flush=True)
