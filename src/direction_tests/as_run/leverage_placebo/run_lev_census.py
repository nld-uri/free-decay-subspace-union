"""Track 7 (leverage-matched placebo): run_gko_census_v2.py of track 2 with one change, the basis file (lev_bases.npz; ROT_* bases included).
Five-history census of the g knock-out / placebo bases at 2.05 w1 through the unchanged engine copy
(engine.census_record, engine.initial, gatecore.galerkin_rom), same job structure as apriori_comparator_2026-11-16/code/run_apriori.py:
rest in 4-record chunks, up and down as carried 51-record chains, rand1/rand2 in 4-record chunks. Writes census/<unit>/<ic>_jj.pkl.
Track-level load gate (outside the engine): v2 (addendum 3): a task starts only when the 1-minute load is <= 14
and the 5-minute load is <= 20 (pause for sustained outside activity). Numerics unchanged.
Usage: python run_gko_census.py WORKERS UNIT [UNIT ...]   (env ICS=rest restricts to the rest history)"""
import os, sys, time, pickle, json
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']: os.environ[k] = '1'
import numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; ST = H.parent / 'engine_copy/full_revised_study'
sys.path.insert(0, str(ST / 'code')); import engine as E; gc = E.gc
OUT = H / 'census'; n = len(E.GRID)
def bases():
    B = dict(np.load(H / 'lev_bases.npz'))
    return B
def gate():
    while os.getloadavg()[0] > 14.0 or os.getloadavg()[1] > 20.0: time.sleep(30)
def chain(task):
    gate(); unit, ic, js = task; B = bases(); full = E.model('FULL')[0]; rom = gc.galerkin_rom(full, B[unit]); Q = rom.Phi; carry = None; t0 = time.time()
    for j in js:
        path = OUT / unit / f'{ic}_{j:02d}.pkl'
        if path.exists(): carry = pickle.load(open(path, 'rb'))['carry']; continue
        z0 = carry if ic in ('up', 'down') and carry is not None else E.initial(Q, ic, j)
        r, carry = E.census_record(rom, Q, ic, j, z0)
        E.save(path, {'record': r, 'carry': carry, 'unit': unit, 'protocol_hash': (ST / 'protocol.sha256').read_text().strip()})
    with open(H / 'progress.log', 'a') as f: f.write(json.dumps(dict(t=time.strftime('%H:%M:%S'), unit=unit, ic=ic, js=[js[0], js[-1]], sec=round(time.time() - t0, 1), load1=round(os.getloadavg()[0], 2))) + '\n')
    return unit, ic, len(js)
if __name__ == '__main__':
    W = int(sys.argv[1]); units = sys.argv[2:]; jobs = []
    for u in units:
        for j in range(n - 1, -1, -4): jobs.append((u, 'rest', list(range(max(0, j - 3), j + 1))))
        if os.environ.get('ICS') == 'rest': continue
        jobs += [(u, 'up', list(range(n))), (u, 'down', list(range(n - 1, -1, -1)))]
        for j in range(n - 1, -1, -4):
            for ic in ('rand1', 'rand2'): jobs.append((u, ic, list(range(max(0, j - 3), j + 1))))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=W) as ex:
        done = list(ex.map(chain, jobs, chunksize=1))
    print('done', len(done), flush=True)
