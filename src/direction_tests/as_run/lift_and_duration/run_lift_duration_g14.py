"""Track 3 production driver: (a) lifted-state test, (b) doubled-duration check.

(a) lift  idx: full model from x = Q q_end, xdot = Q qdot_end (stored z_end of the spurious reduced record,
    phase zero, t = 2900 T), same A and Om, classified by the frozen engine's census_record (n_set 1500,
    n_samp 400, n_lyap 1000, rtol 1e-10, atol 1e-12, mmax 64, per_tol 1e-6, Newton confirmation, Lyapunov
    thresholds, transient relabel) with seed = j as in the census.  Extras: 100-period shadowing diagnostic
    and the distance of a periodic lifted attractor to the full-model census orbit of the same history.
(b) dur   idx: reduced model continued from its stored end state q_end (t = 2900 T) with the same census_record
    call: strobe window 4400-4800 T, Lyapunov 4800-5800 T, total 5800 T = 2 x 2900 T.
Addendum 1: gate 14, zero-byte placeholders count as not done, task list tasks_g14.csv.
Usage: python run_lift_duration_g14.py <workers>   (task list from tasks.csv; finished tasks skipped)"""
import sys, os, csv, json, time, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lift_engine as L
import numpy as np
E, gc = L.E, L.gc
HERE = Path(__file__).resolve().parents[1]
RES = HERE / 'results'; LOG = HERE / 'logs' / 'progress.log'
ROWS = list(csv.DictReader(open(HERE / 'spurious_records.csv')))
Z = np.load(HERE / 'lift_inputs.npz')
N_SHADOW = 100

def log(d):
    d['t'] = time.strftime('%Y-%m-%d %H:%M:%S'); d['load1'] = round(os.getloadavg()[0], 2)
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, 'a') as f: f.write(json.dumps(d) + '\n')

def full_orbit_points(full, z, A, m):
    pts = [np.asarray(z, float)]
    for _ in range(m - 1):
        zn, _, inf = gc.flow_map(full, pts[-1], A, E.OM, 1, False, 1e-11, 1e-13)
        pts.append(zn)
    return np.array(pts)

def task(t):
    mode, idx = t; idx = int(idx); r = ROWS[idx]; j = int(r['j']); unit = r['unit']
    path = RES / mode / f'{idx:03d}.pkl'
    if path.exists() and path.stat().st_size > 0: return mode, idx, 'skip'
    gc.wait_for_load(limit=14.0, poll=30.0)
    t0 = time.time(); start = time.strftime('%Y-%m-%d %H:%M:%S')
    R = L.rom(unit); full = E.model('FULL')[0]; A = E.GRID[j]
    out = dict(mode=mode, idx=idx, basis=r['basis'], unit=unit, j=j, ic=r['ic'], A=A, start=start)
    if mode == 'lift':
        z0 = Z['z_end_lift'][idx].copy()
        assert np.allclose(E.lift(R.Phi, Z['z_end_red'][idx])[0], z0, rtol=0, atol=1e-12)
        try:
            rec, _ = E.census_record(full, np.eye(40), 'lift', j, z0)
        except RuntimeError as e:
            rec = dict(type='DIV', error=repr(e))
        out['record'] = rec
        # shadowing diagnostic: full vs reduced, first N_SHADOW periods from the same (lifted) state
        sf = gc.strobe(full, z0, A, E.OM, 0, N_SHADOW, 1e-10, 1e-12)
        sr = gc.strobe(R, Z['z_end_red'][idx], A, E.OM, 0, N_SHADOW, 1e-10, 1e-12)
        if sf is not None and sr is not None:
            F = sf['S']; Rl = E.lift(R.Phi, sr['S']); Q = R.Phi
            scale = np.max(np.linalg.norm(Rl, axis=1))
            Pperp = lambda X: np.hstack([X[:, :40] - (X[:, :40] @ Q) @ Q.T, X[:, 40:] - (X[:, 40:] @ Q) @ Q.T])
            out['shadow_dist'] = np.linalg.norm(F - Rl, axis=1) / scale
            out['shadow_outfrac'] = np.linalg.norm(Pperp(F), axis=1) / np.linalg.norm(F, axis=1)
            out['shadow_x29_full'] = F[:, 28]; out['shadow_x29_red'] = Rl[:, 28]
        # same periodic solution as the full-model census record of this history?
        ft = r['full_type']; mf = int(ft[1:])
        if rec['type'].startswith('P') and 'z_end' in rec:
            pts = full_orbit_points(full, Z['z_end_full_census'][idx], A, mf)
            d = np.linalg.norm(pts - rec['z_end'], axis=1) / np.linalg.norm(pts, axis=1)
            out['dist_to_full_census_orbit'] = float(d.min())
    else:
        z0 = Z['z_end_red'][idx].copy()
        try:
            rec, _ = E.census_record(R, R.Phi, 'dur2x', j, z0)
        except RuntimeError as e:
            rec = dict(type='DIV', error=repr(e))
        out['record'] = rec
    out['wall_task'] = time.time() - t0; out['end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix('.tmp')
    pickle.dump(out, open(tmp, 'wb'), protocol=4); os.replace(tmp, path)
    log(dict(event='done', mode=mode, idx=idx, basis=r['basis'], j=j, ic=r['ic'], type=out['record']['type'],
             wall=round(out['wall_task'], 1)))
    return mode, idx, out['record']['type']

if __name__ == '__main__':
    nw = int(sys.argv[1]); (HERE / 'logs').mkdir(exist_ok=True)
    tasks = [(x['mode'], int(x['idx'])) for x in csv.DictReader(open(HERE / 'tasks_g14.csv'))]
    log(dict(event='start', n_tasks=len(tasks), workers=nw))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=nw) as ex:
        for res in ex.map(task, tasks, chunksize=1):
            pass
    log(dict(event='finished'))
