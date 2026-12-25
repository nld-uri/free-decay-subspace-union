"""Track 6: converts every held-out census record (.pkl, workspace only) into one compressed .npz per case and unit,
then reloads each .npz and verifies it bit for bit against the pickles (every array: dtype, shape and bytes equal;
every non-array field: equal after a JSON round trip, which is exact for Python floats). Writes MANIFEST.md.
Layout of each npz: 'keys' (record order 'ic_jj'), for record k the arrays 'r{k:02d}__<field>' (strobe_states,
strobe_states_red, dense_states, z_end, z_end_red, carry, ...) and 'r{k:02d}__meta_json' (all non-array fields,
including type, period, lyap, transient_check).
Usage: python export_raw.py <S2 dir> <out dir>"""
import sys, json, pickle, hashlib
from pathlib import Path
import numpy as np

S2 = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)


def split(obj, prefix, arrays, meta):
    for k, v in obj.items():
        if isinstance(v, np.ndarray):
            arrays[f'{prefix}__{k}'] = v
        elif isinstance(v, dict):
            sub = {}
            split(v, f'{prefix}__{k}', arrays, sub)
            meta[k] = sub
        else:
            meta[k] = v.item() if isinstance(v, np.generic) else v


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return {'__ndarray__': x.tolist(), 'dtype': str(x.dtype), 'shape': list(x.shape)}
    return x


rows = []
for cdir in sorted(S2.glob('census_M*')):
    case = cdir.name.split('_')[1]
    for udir in sorted(p for p in cdir.iterdir() if p.is_dir()):
        files = sorted(udir.glob('*.pkl'))
        arrays, metas, keys = {}, [], []
        for k, p in enumerate(files):
            d = pickle.load(open(p, 'rb'))
            top = {'record': d['record'], 'carry': d['carry']}
            meta = {}
            split(top, f'r{k:02d}', arrays, meta)
            meta['unit'], meta['case'] = d['unit'], d['case']
            arrays[f'r{k:02d}__meta_json'] = np.array(json.dumps(jsonable(meta)))
            keys.append(p.stem)
        arrays['keys'] = np.array(keys)
        fn = OUT / f'holdout_110w7_{case}_{udir.name}.npz'
        np.savez_compressed(fn, **arrays)
        # verify bit for bit
        z = np.load(fn, allow_pickle=False)
        ok = True
        for k, p in enumerate(files):
            d = pickle.load(open(p, 'rb'))
            a2, m2 = {}, {}
            split({'record': d['record'], 'carry': d['carry']}, f'r{k:02d}', a2, m2)
            m2['unit'], m2['case'] = d['unit'], d['case']
            for name, arr in a2.items():
                b = z[name]
                ok &= (b.dtype == arr.dtype and b.shape == arr.shape and b.tobytes() == arr.tobytes())
            ok &= str(z[f'r{k:02d}__meta_json']) == json.dumps(jsonable(m2))
        ok &= list(z['keys']) == [p.stem for p in files]
        rows.append(dict(file=fn.name, case=case, unit=udir.name, records=len(files), verified=bool(ok),
                         sha256=hashlib.sha256(fn.read_bytes()).hexdigest(), bytes=fn.stat().st_size))
        assert ok, fn
with open(OUT / 'MANIFEST.md', 'w') as f:
    f.write('# Raw per-record arrays, track 6 (p_rule): held-out membrane census at Omega = 1.10 w7\n\n'
            'Source: per-record .pkl checkpoints written by run_membrane_benchmark.run_job (unchanged stage-2 engine) in the track 6 workspace, '
            'converted by export_raw.py (saved with the track results in part2_compute_2026-12-07/p_rule/). Each file was reloaded and checked '
            'bit for bit against the pickles (arrays: dtype, shape and bytes; other fields: exact JSON round trip).\n\n'
            '| file | case | unit | records | verified | sha256 | bytes |\n|---|---|---|---|---|---|---|\n')
    for r in rows:
        f.write(f"| {r['file']} | {r['case']} | {r['unit']} | {r['records']} | {r['verified']} | {r['sha256']} | {r['bytes']} |\n")
    f.write(f"\nTotal: {len(rows)} files, {sum(r['records'] for r in rows)} records.\n")
print(len(rows), sum(r['records'] for r in rows), all(r['verified'] for r in rows))
