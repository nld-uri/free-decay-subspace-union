"""Census of an SSM model with the frozen settings: same grid, histories, settling, period test, Lyapunov test and transient check
as engine.census_record. Differences forced by the model type, and only these: (1) states are lifted by the SSM map instead of a
matrix; (2) the starting state is projected on the SSM; (3) a run whose state leaves every bound (gatecore status != 0, type DIV) is
stored as DIV with the forcing period at which it happened, where engine.py raises an error; the next amplitude of a carried history
then starts from rest, the engine's own start when no carried state exists.
Usage: python ssm_census.py SHARD/NSHARDS UNIT [UNIT ...]"""
import os, sys, time, pickle, json
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']: os.environ[k] = '1'
from pathlib import Path
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
H = PT.SSM; os.environ.setdefault('NUMBA_CACHE_DIR', str(PT.out('.numba_cache')))
import numba, numpy as np
ST = PT.STUDY; sys.path[:0] = [str(PT.ENGINE_CODE), str(Path(__file__).resolve().parent)]
import engine as E; gc = E.gc
import ssm_model as sm
gc.integrate = sm.make_integrate(gc, gc.integrate)
OUT = PT.out('ssm_comparator', 'census'); n = len(E.GRID); T = 2 * np.pi / E.OM
_cache = {}
def model(unit):
    if unit not in _cache: _cache[unit] = sm.SSMSystem(H / 'models' / f'{unit}.mat')
    return _cache[unit]
def initial(S, kind, j):
    z = np.zeros(80)
    if kind.startswith('rand'):
        rng = np.random.default_rng(100003 * int(kind[4:]) + j); sx, sv = E.PLAN['random_scales']
        z = np.r_[sx * rng.standard_normal(40) / np.sqrt(40), sv * rng.standard_normal(40) / np.sqrt(40)]
    return S.project(z, E.GRID[j])
def compact(raw, S, kind, j):
    A = E.GRID[j]; r = {k: raw[k] for k in ['type', 'A', 'Om', 'n_set', 'n_samp', 'wall', 'period', 'mult_max', 'lyap', 'rho_peak', 'confirm'] if k in raw}; r.update(ic=kind, j=j)
    X = S.lift(raw['section'], np.zeros(len(raw['section'])), A)
    r.update(strobe_x=X[:, 28], strobe_v=X[:, 68], strobe_last=X[-1], mismatch_min=float(np.min(raw['mismatch'])), strobe_states=X[-400:].astype(np.float32), strobe_states_red=raw['section'][-400:].astype(np.float32))
    D = S.lift(raw['dense'], np.arange(1, len(raw['dense']) + 1) * T / 32, A); r.update(dense_x=D[:, 28], dense_states=D.astype(np.float32), amp=float(np.max(np.linalg.norm(D[:, :40], axis=1))))
    if raw.get('z_end') is not None: r.update(z_end_red=raw['z_end'], z_end=S.lift(raw['z_end'], np.zeros(1), A)[0])
    return r
def census_record(S, kind, j, z0):
    kw = {k: E.PLAN['census'][k] for k in ['n_set', 'n_samp', 'n_lyap', 'rtol', 'atol', 'mmax', 'per_tol', 'lam_chaos', 'lam_qp']}; t = time.time()
    raw = gc.settle_and_classify(S, z0, E.GRID[j], E.OM, seed=j, n_dense=32, dense_per=8, **kw)
    if raw.get('type') == 'DIV':
        return dict(type='DIV', A=E.GRID[j], Om=E.OM, ic=kind, j=j, div_status=S.last['status'], div_period=S.last['t'] / T, wall=time.time() - t), None
    carry = raw.get('z_end', z0).copy(); r = compact(raw, S, kind, j)
    if r['type'] in ['QP', 'CH', 'UND']:
        rr = {'A': r['A'], 'Om': E.OM, 'z_end': r['z_end_red'], 'strobe_states': r['strobe_states_red']}; check = E.tn.check_record(S, rr, kw['n_lyap']); r['transient_check'] = check
        if check.get('slow_transient'): r['type_orig'] = r['type']; r['type'] = 'P1'
    r['wall'] = time.time() - t; return r, carry
def chain(task):
    unit, ic, js = task; S = model(unit); carry = None
    for j in js:
        path = OUT / unit / f'{ic}_{j:02d}.pkl'
        if path.exists(): carry = pickle.load(open(path, 'rb'))['carry']; continue
        z0 = carry if ic in ('up', 'down') and carry is not None else initial(S, ic, j)
        r, carry = census_record(S, ic, j, z0)
        E.save(path, {'record': r, 'carry': carry, 'unit': unit, 'protocol_hash': (ST / 'protocol.sha256').read_text().strip()})
        with open(PT.out('ssm_comparator') / 'progress.log', 'a') as f: f.write(json.dumps(dict(t=time.strftime('%H:%M:%S'), unit=unit, ic=ic, j=j, type=r['type'], sec=round(r['wall'], 1))) + '\n')
    return unit, ic, len(js)
def jobs_for(u):
    J = [(u, 'up', list(range(n))), (u, 'down', list(range(n - 1, -1, -1)))]
    for j in range(n - 1, -1, -4):
        for ic in ('rest', 'rand1', 'rand2'): J.append((u, ic, list(range(max(0, j - 3), j + 1))))
    return J
if __name__ == '__main__':
    # shard i of W: independent processes instead of a pool (the sandbox blocks semaphores); numerics unaffected
    i, W = map(int, sys.argv[1].split('/')); jobs = [x for u in sys.argv[2:] for x in jobs_for(u)]
    for x in jobs[i::W]: chain(x)
    print('done shard', i, len(jobs[i::W]), flush=True)
