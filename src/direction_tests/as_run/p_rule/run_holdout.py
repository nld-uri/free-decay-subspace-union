"""Track 6 held-out census at Omega = 1.10 w7 (predeclaration.md Sect. 7; addendum_holdout.md).
Calls run_membrane_benchmark.run_job (stage-2 engine, unchanged; workspace copy) with the protocol dict's Om replaced
by 1.10 * w_hat[6]; every other setting from membrane_protocol.json. FULL first, then the units in
bases_holdout_<case>.npz (optionally restricted by a unit list file). Records land in <S2>/census_<case>/<unit>/ as
per-record .pkl checkpoints (resumable). Two single-threaded workers; no dispatch while the 1-min load > 14;
pause while the 5-min load > 20.
Usage: python run_holdout.py <S2 dir> <out dir> [unit_list.txt]"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import numpy as np

S2 = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(S2))
sys.dont_write_bytecode = True
import run_membrane_benchmark as rmb  # noqa: E402
from membrane_common import build_membrane_system  # noqa: E402

N_WORKERS = int(os.environ.get('N_WORKERS', '2'))
BTAG = os.environ.get('BASES_TAG', 'holdout')
LOAD1_MAX, LOAD5_MAX = 14.0, 20.0
LOG = OUT / (os.environ.get('BASES_TAG', 'holdout') + '_progress.log')


def log(msg):
    with open(LOG, 'a') as f:
        f.write(time.strftime('%H:%M:%S ') + msg + '\n')


def holdout_proto():
    proto = json.load(open(S2 / 'membrane_protocol.json'))
    mem = build_membrane_system(**proto['m_args'])
    proto['Om'] = 1.10 * float(mem['w'][6])
    return proto


def unit_jobs(case, u, bf, proto):
    n = len(proto['grid'])
    js = [(case, u, 'up', list(range(n)), proto, bf), (case, u, 'down', list(range(n - 1, -1, -1)), proto, bf)]
    js += [(case, u, 'rest', list(range(max(0, j - 4), j + 1)), proto, bf) for j in range(n - 1, -1, -5)]
    return js


def done_already(jb):
    return all((S2 / f'census_{jb[0]}' / jb[1] / f'{jb[2]}_{j:02d}.pkl').exists() for j in jb[3])


def main():
    proto = holdout_proto()
    json.dump(proto, open(OUT / 'holdout_protocol_dump.txt', 'w'), indent=2)
    only = set(open(sys.argv[3]).read().split()) if len(sys.argv) > 3 else None
    jobs = []
    for case in ('M1', 'M2'):
        jobs += unit_jobs(case, 'FULL', '', proto)
    for case in ('M1', 'M2'):
        bf = str(OUT / f'bases_{BTAG}_{case}.npz')
        for u in np.load(bf).files:
            if only is None or u in only:
                jobs += unit_jobs(case, u, bf, proto)
    n_all = len(jobs)
    jobs = [jb for jb in jobs if not done_already(jb)]
    log(f'start: Om = {proto["Om"]:.6f}; {n_all} jobs listed, {n_all - len(jobs)} complete, {len(jobs)} to run')
    t0 = time.time()
    pending, done = {}, 0
    full_jobs = [jb for jb in jobs if jb[1] == 'FULL']
    other = [jb for jb in jobs if jb[1] != 'FULL']
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        queue = full_jobs + other
        i = 0
        while i < len(queue) or pending:
            while i < len(queue) and len(pending) < N_WORKERS:
                # FULL records must exist before any reduced unit is dispatched (the order of the predeclaration)
                if queue[i][1] != 'FULL' and any(jb[1] == 'FULL' for jb in pending.values()):
                    break
                l1, l5, _ = os.getloadavg()
                if (l1 > LOAD1_MAX or l5 > LOAD5_MAX) and pending:
                    break
                while (l1 > LOAD1_MAX or l5 > LOAD5_MAX) and not pending:
                    log(f'paused: load {l1:.1f} / {l5:.1f}')
                    time.sleep(60)
                    l1, l5, _ = os.getloadavg()
                jb = queue[i]; i += 1
                pending[ex.submit(rmb.run_job, jb)] = jb
            if pending:
                fin, _ = wait(list(pending), timeout=30, return_when=FIRST_COMPLETED)
                for f in fin:
                    jb = pending.pop(f)
                    try:
                        c, u, ic, nj = f.result()
                        done += 1
                        log(f'done {done}/{len(jobs)} {c} {u} {ic} ({nj} amps) elapsed {time.time() - t0:.0f}s load {os.getloadavg()[0]:.1f}')
                    except Exception as e:  # noqa: BLE001
                        log(f'FAILED {jb[0]} {jb[1]} {jb[2]} js={jb[3][0]}..{jb[3][-1]}: {e!r}')
    log(f'finished all {len(jobs)} jobs in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
