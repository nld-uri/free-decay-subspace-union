"""Five-history census of the a priori comparator bases at the two transfer frequencies of the fixed protocol
(sod_comparator_2026-11-15/transfer_protocol.json), frozen engine. Writes transfer/<tag>/<unit>/<ic>_jj.pkl under this folder."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, pickle, json, hashlib, numpy as np
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; PB = PT.PB; ST = PB / 'fix_exploration_2026-11-10/full_revised_study'; SD = PB / 'sod_comparator_2026-11-15'
sys.path.insert(0, str(PT.ENGINE_CODE)); import engine as E; gc = E.gc
PR = json.load(open(SD / 'transfer_protocol.json')); assert hashlib.sha256((SD / 'transfer_protocol.json').read_bytes()).hexdigest() == (SD / 'transfer_protocol.sha256').read_text().strip()
BASE = dict(np.load(H / 'apriori_bases.npz')); UNITS = ['KRY12b', 'KRY12a', 'SHB12']; n = len(E.GRID)
def chain(task):
    tag, unit, ic, js = task; E.OM = PR['frequencies'][tag]; full = E.model('FULL')[0]; rom = gc.galerkin_rom(full, BASE[unit]); Q = rom.Phi; carry = None
    for j in js:
        path = PT.w(H / 'transfer') / tag / unit / f'{ic}_{j:02d}.pkl'
        if path.exists(): carry = pickle.load(open(path, 'rb'))['carry']; continue
        gc.wait_for_load(12.0)
        z0 = carry if ic in ('up', 'down') and carry is not None else E.initial(Q, ic, j)
        r, carry = E.census_record(rom, Q, ic, j, z0); assert abs(r['Om'] - E.OM) < 1e-15
        E.save(path, {'record': r, 'carry': carry, 'unit': unit, 'tag': tag, 'protocol_hash': (SD / 'transfer_protocol.sha256').read_text().strip()})
    return tag, unit, ic, len(js)
if __name__ == '__main__':
    jobs = []
    for tag in PR['frequencies']:
        for u in UNITS: jobs += [(tag, u, 'up', list(range(n))), (tag, u, 'down', list(range(n - 1, -1, -1)))]
    for tag in PR['frequencies']:
        for j in range(n - 1, -1, -4):
            for u in UNITS:
                for ic in ('rest', 'rand1', 'rand2'): jobs.append((tag, u, ic, list(range(max(0, j - 3), j + 1))))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=4) as ex: print('done', len(list(ex.map(chain, jobs, chunksize=1))), flush=True)
