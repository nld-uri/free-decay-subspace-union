"""Track 5 combined census driver (replaces run_rotation_census.py and run_sweep_census.py from 16:40 on 7 Dec,
on the lead's reprioritization). Same engine call (run_membrane_benchmark.run_job, unchanged), same records
(resumes from per-record .pkl checkpoints). Priority: (1) sweep units that cut no degenerate pair,
(2) the other sweep units, (3) the remaining rotation units. Three single-threaded workers; no job is
dispatched while the one-minute load exceeds 10
(raised to 14 for the night of 7 Dec on the lead's instruction; also paused while the 5-min load exceeds 20)."""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, time, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import numpy as np

OUT = Path(__file__).resolve().parent
S2 = Path(os.environ['STAGE2_DIR'])
sys.path.insert(0, str(S2))
import run_membrane_benchmark as rmb  # noqa: E402

N_WORKERS = 3
LOAD_MAX = 14.0  # raised from 10 at 17:3x on the lead's instruction for the night of 7 Dec
LOAD5_MAX = 20.0  # pause while the 5-min load average exceeds 20 (outside activity sustained > 5 min)


def too_busy():
    l1, l5, _ = os.getloadavg()
    return l1 > LOAD_MAX or l5 > LOAD5_MAX, l1, l5
LOG = OUT / 'all_progress.log'


def log(msg):
    with open(LOG, 'a') as f:
        f.write(time.strftime('%H:%M:%S ') + msg + '\n')


def unit_jobs(case, u, bf, proto):
    n = len(proto['grid'])
    js = [(case, u, 'up', list(range(n)), proto, bf), (case, u, 'down', list(range(n - 1, -1, -1)), proto, bf)]
    js += [(case, u, 'rest', list(range(max(0, j - 4), j + 1)), proto, bf) for j in range(n - 1, -1, -5)]
    return js


def main():
    proto = json.load(open(S2 / 'membrane_protocol.json'))
    geo = list(csv.DictReader(open(OUT / 'sweep_geometry.csv')))
    sw = {c: set(np.load(OUT / f'bases_sweep_{c}.npz').files) for c in ('M1', 'M2')}
    tier1, tier2 = [], []
    for r in sorted(geo, key=lambda r: (abs(int(r['P']) - 12), int(r['P']))):
        if r['unit'] not in sw[r['case']]:
            continue
        bf = str(OUT / f"bases_sweep_{r['case']}.npz")
        (tier1 if r['cuts_cluster'] == 'False' else tier2).extend(unit_jobs(r['case'], r['unit'], bf, proto))
    tier3 = []
    for fam in ['M10S2', 'MT12', 'U12', 'POD12']:
        for case in ('M1', 'M2'):
            bf = str(OUT / f'bases_rot_{case}.npz')
            for u in np.load(bf).files:
                if u.startswith(fam + '__'):
                    tier3.extend(unit_jobs(case, u, bf, proto))
    jobs = tier1 + tier2 + tier3
    n_all = len(jobs)
    done_already = lambda jb: all((S2 / f'census_{jb[0]}' / jb[1] / f'{jb[2]}_{j:02d}.pkl').exists() for j in jb[3])
    jobs = [jb for jb in jobs if not done_already(jb)]
    t1_units = sorted({(jb[0], jb[1]) for jb in tier1})
    log(f'start: {n_all} jobs listed (tier1 {len(tier1)}, tier2 {len(tier2)}, tier3 {len(tier3)}), {n_all - len(jobs)} already complete, {len(jobs)} to run')
    t0 = time.time()
    pending, done = set(), 0
    tier1_reported = False
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        it = iter(jobs)
        exhausted = False
        while not exhausted or pending:
            while not exhausted and len(pending) < N_WORKERS:
                busy, l1, l5 = too_busy()
                if busy and pending:
                    break
                while busy and not pending:
                    log(f'paused: load {l1:.1f} (5-min {l5:.1f})')
                    time.sleep(60)
                    busy, l1, l5 = too_busy()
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
            if not tier1_reported and all(len(list((S2 / f'census_{c}' / u).glob('*.pkl'))) >= 75 for c, u in t1_units):
                log('TIER1 COMPLETE: all sweep units that cut no degenerate pair are done')
                tier1_reported = True
    log(f'finished all {len(jobs)} jobs in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
