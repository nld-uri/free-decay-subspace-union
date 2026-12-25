"""Packs the raw per-record census pickles of each unit (census/<unit>/<ic>_jj.pkl) into one compressed npz per unit and verifies
the round trip bit for bit. Every array leaf of each pickle dict (including nested dicts such as record['transient_check']) is stored
under the key '<ic>_<jj>/<path>'; all non-array leaves (str, int, float, bool, None, lists) go into one JSON string per record under
'<ic>_<jj>/__scalars__' (floats written with repr precision, exact round trip). Verification rebuilds each dict from the npz and
compares it with the pickle: arrays by dtype, shape and np.array_equal (NaN-aware), scalars by equality.
Usage: python pack_records_npz.py OUTDIR UNIT [UNIT ...]; writes OUTDIR/<unit>_records.npz and OUTDIR/pack_report.csv."""
import sys, json, pickle, csv, hashlib, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
def flatten(d, pre, arrs, scal):
    for k, v in d.items():
        p = f'{pre}{k}'
        if isinstance(v, dict): flatten(v, p + '.', arrs, scal)
        elif isinstance(v, np.ndarray): arrs[p] = v
        elif isinstance(v, (np.floating, np.integer, np.bool_)): scal[p] = ['npscalar', v.dtype.str, v.item()]
        else: scal[p] = ['py', v]
def enc(o):
    if isinstance(o, float): return {'__f__': repr(o)}
    if isinstance(o, (list, tuple)): return {'__l__': [enc(x) for x in o], 't': type(o).__name__}
    if isinstance(o, (np.floating, np.integer, np.bool_)): return {'__n__': o.dtype.str, 'v': enc(o.item())}
    if isinstance(o, np.ndarray): raise TypeError('array inside list')
    return o
def dec(o):
    if isinstance(o, dict) and '__f__' in o: return float(o['__f__'])
    if isinstance(o, dict) and '__l__' in o: x = [dec(y) for y in o['__l__']]; return tuple(x) if o['t'] == 'tuple' else x
    if isinstance(o, dict) and '__n__' in o: return np.dtype(o['__n__']).type(dec(o['v']))
    return o
def same(a, b):
    if isinstance(a, np.ndarray): return isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind in 'fc')
    if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b): return True
    if isinstance(a, dict): return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)): return type(a) == type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) == type(b) and a == b
def unflatten(arrs, scal):
    d = {}
    for p, v in list(arrs.items()) + [(p, (np.dtype(s[1]).type(s[2]) if s[0] == 'npscalar' else dec(s[1]))) for p, s in scal.items()]:
        cur = d; ks = p.split('.')
        for k in ks[:-1]: cur = cur.setdefault(k, {})
        cur[ks[-1]] = v
    return d
if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); rep = []
    for u in sys.argv[2:]:
        files = sorted((H / 'census' / u).glob('*.pkl')); store = {}; orig = {}
        for f in files:
            d = pickle.load(open(f, 'rb')); rid = f.stem; orig[rid] = d; arrs = {}; scal = {}
            flatten(d, '', arrs, scal)
            for p, a in arrs.items(): store[f'{rid}/{p}'] = a
            store[f'{rid}/__scalars__'] = np.array(json.dumps({p: ([s[0], s[1], enc(s[2])] if s[0] == 'npscalar' else [s[0], enc(s[1])]) for p, s in scal.items()}))
        path = out / f'{u}_records.npz'; np.savez_compressed(path, **store)
        Z = np.load(path, allow_pickle=False); ok = 0
        for rid, d in orig.items():
            arrs = {k.split('/', 1)[1]: Z[k] for k in Z.files if k.startswith(rid + '/') and not k.endswith('/__scalars__')}
            sj = json.loads(str(Z[f'{rid}/__scalars__'])); scal = {p: (['npscalar', s[1], dec(s[2])] if s[0] == 'npscalar' else ['py', dec(s[1])]) for p, s in sj.items()}
            ok += same(d, unflatten(arrs, scal))
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        rep.append([u, len(files), ok, path.name, path.stat().st_size, h]); print(u, len(files), ok, path.stat().st_size, h[:12], flush=True)
    with open(out / 'pack_report.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['unit', 'n_pickles', 'n_verified_identical', 'npz_file', 'bytes', 'sha256']); w.writerows(rep)
