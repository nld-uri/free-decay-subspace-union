"""Five-history census at the two transfer frequencies of transfer_protocol.json, fixed bases, frozen engine.
The engine reads its forcing frequency from the module global OM at call time; each task sets it explicitly.
Writes transfer/<tag>/<unit>/<ic>_jj.pkl under this folder."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, pickle, json, hashlib, numpy as np
from pathlib import Path
H = PT.PB / 'sod_comparator_2026-11-15'; PB = PT.PB; ST = PB / 'fix_exploration_2026-11-10/full_revised_study'
sys.path.insert(0, str(PT.ENGINE_CODE)); import engine as E; gc = E.gc
PR = json.load(open(H / 'transfer_protocol.json')); assert hashlib.sha256((H / 'transfer_protocol.json').read_bytes()).hexdigest() == (H / 'transfer_protocol.sha256').read_text().strip()
L = np.load(PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz'); S = np.load(H / 'sod_bases.npz')
BASE = {**{u: L[u] for u in ('U12a', 'MT12', 'MD12', 'POD12')}, 'SOD12': S['SOD12']}; n = len(E.GRID)
def chain(task):
    tag, unit, ic, js = task; E.OM = PR['frequencies'][tag]; full = E.model('FULL')[0]
    sysm, Q = (full, np.eye(40)) if unit == 'FULL' else (lambda r: (r, r.Phi))(gc.galerkin_rom(full, BASE[unit])); carry = None
    for j in js:
        path = PT.w(H / 'transfer') / tag / unit / f'{ic}_{j:02d}.pkl'
        if path.exists(): carry = pickle.load(open(path, 'rb'))['carry']; continue
        gc.wait_for_load(12.0)
        z0 = carry if ic in ('up', 'down') and carry is not None else E.initial(Q, ic, j)
        r, carry = E.census_record(sysm, Q, ic, j, z0); assert abs(r['Om'] - E.OM) < 1e-15
        E.save(path, {'record': r, 'carry': carry, 'unit': unit, 'tag': tag, 'protocol_hash': (H / 'transfer_protocol.sha256').read_text().strip()})
        print(json.dumps({'tag': tag, 'unit': unit, 'ic': ic, 'j': j, 'type': r['type'], 's': round(r['wall'], 1)}), flush=True)
    return tag, unit, ic, len(js)
if __name__ == '__main__':
    jobs = []
    for tag in PR['frequencies']:
        for u in PR['units']: jobs += [(tag, u, 'up', list(range(n))), (tag, u, 'down', list(range(n - 1, -1, -1)))]
    for tag in PR['frequencies']:
        for j in range(n - 1, -1, -4):
            for u in PR['units']:
                for ic in ('rest', 'rand1', 'rand2'): jobs.append((tag, u, ic, list(range(max(0, j - 3), j + 1))))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as ex: print('done', len(list(ex.map(chain, jobs, chunksize=1))), flush=True)
