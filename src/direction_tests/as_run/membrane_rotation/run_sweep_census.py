"""Track 5 sweep census driver (addendum 02), same structure as run_rotation_census.py.
Track 5 census driver. Calls run_membrane_benchmark.run_job (stage-2 engine, unchanged) on the
rotation variants in bases_rot_<case>.npz. Records land in <STAGE2_DIR>/census_<case>/<unit>/ (workspace copy)
as per-record .pkl checkpoints (resumable). Two workers; no job is dispatched while the 1-min load > 10.
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import numpy as np

OUT = Path(__file__).resolve().parent
S2 = Path(os.environ['STAGE2_DIR'])
sys.path.insert(0, str(S2))
import run_membrane_benchmark as rmb  # noqa: E402

N_WORKERS = int(os.environ.get('N_WORKERS', '2'))
LOAD_MAX = 10.0
LOG = OUT / 'sweep_progress.log'
ROT_LOG = OUT / 'progress.log'


def cap():
    done = ROT_LOG.exists() and 'finished all' in ROT_LOG.read_text()
    return 3 if done else 1


def log(msg):
    with open(LOG, 'a') as f:
        f.write(time.strftime('%H:%M:%S ') + msg + '\n')


def main():
    proto = json.load(open(S2 / 'membrane_protocol.json'))
    n = len(proto['grid'])
    jobs = []
    for P in (11, 13, 10, 14, 15, 16):
        for case in ('M1', 'M2'):
            bf = str(OUT / f'bases_sweep_{case}.npz')
            units = [u for u in np.load(bf).files if u.endswith(f'_P{P}')]
            for u in units:
                jobs.append((case, u, 'up', list(range(n)), proto, bf))
                jobs.append((case, u, 'down', list(range(n - 1, -1, -1)), proto, bf))
                for j in range(n - 1, -1, -5):
                    jobs.append((case, u, 'rest', list(range(max(0, j - 4), j + 1)), proto, bf))
    n_all = len(jobs)
    jobs = [jb for jb in jobs if not all((S2 / f'census_{jb[0]}' / jb[1] / f'{jb[2]}_{j:02d}.pkl').exists() for j in jb[3])]
    log(f'{n_all - len(jobs)} jobs already complete, skipped')
    log(f'start: {len(jobs)} jobs, worker cap 1 while the rotation census runs, 3 afterwards')
    t0 = time.time()
    pending, done = set(), 0
    with ProcessPoolExecutor(max_workers=3) as ex:
        it = iter(jobs)
        exhausted = False
        while not exhausted or pending:
            while not exhausted and len(pending) < cap():
                la = os.getloadavg()[0]
                if la > LOAD_MAX and pending:
                    break
                while la > LOAD_MAX and not pending:
                    log(f'paused: load {la:.1f}')
                    time.sleep(60)
                    la = os.getloadavg()[0]
                try:
                    jb = next(it)
                except StopIteration:
                    exhausted = True
                    break
                pending.add(ex.submit(rmb.run_job, jb))
            if pending:
                fin, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for f in fin:
                    c, u, ic, nj = f.result()
                    done += 1
                    log(f'done {done}/{len(jobs)} {c} {u} {ic} ({nj} amps) elapsed {time.time() - t0:.0f}s load {os.getloadavg()[0]:.1f}')
    log(f'finished all {len(jobs)} jobs in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
