"""Step 1 of the bounded probe: does the 12-mode truncation invent chaos on a chain with distributed nonlinearity?
Rest history, 51 amplitudes, frozen census engine and classifier; full model and MT12 for each variant."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, pickle, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import dist_systems as DS
E = DS.E; gc = DS.gc; H = DS.H; OUT = PT.w(H / 'census')
MT12 = np.load(DS.PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz')['MT12']
def validate(variant):
    """sparse and dense kernels agree on the new full system (state and variational flow over one forcing period)"""
    import gatecore_sparse as sg
    s = DS.system(variant); rng = np.random.default_rng(1); z0 = 0.3 * rng.standard_normal(80); T = 2 * np.pi / E.OM
    a = E._dense_integrate(s, z0, 0.0, np.array([T]), 50.0, E.OM, rtol=1e-10, atol=1e-12)[0]; b = sg.integrate(s, z0, 0.0, np.array([T]), 50.0, E.OM, rtol=1e-10, atol=1e-12)[0]
    fa = gc.flow_map(s, z0, 50.0, E.OM); return float(np.max(np.abs(a - b))), float(np.max(np.abs(np.asarray(fa[0])))) 
def chain(task):
    variant, unit, js = task; full = DS.system(variant)
    if unit == 'FULL': sysm, Q = full, np.eye(40)
    else: sysm = gc.galerkin_rom(full, MT12); Q = sysm.Phi
    for j in js:
        path = OUT / variant / unit / f'rest_{j:02d}.pkl'
        if path.exists(): continue
        try: r, carry = E.census_record(sysm, Q, 'rest', j, E.initial(Q, 'rest', j))
        except RuntimeError as e: r, carry = {'type': 'DIV', 'A': E.GRID[j], 'j': j, 'ic': 'rest', 'err': str(e)}, None
        E.save(path, {'record': r, 'carry': carry, 'unit': unit, 'variant': variant})
    return task[:2]
if __name__ == '__main__':
    for v in ('FND', 'FPU'): print('kernel check', v, validate(v), flush=True)
    n = len(E.GRID); jobs = []
    for j in range(n - 1, -1, -3):
        for v in ('FPU', 'FND'):
            for u in ('FULL', 'MT12'): jobs.append((v, u, list(range(max(0, j - 2), j + 1))))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as ex: print('done', len(list(ex.map(chain, jobs, chunksize=1))), flush=True)
