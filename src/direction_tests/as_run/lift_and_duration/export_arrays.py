"""Export every stored array of the per-task result pickles into npz files (the tree does not take pickles):
lift_record_arrays.npz and duration_record_arrays.npz, rows ordered by result index (key 'idx')."""
import pickle
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parents[1]
KEYS = ['strobe_x', 'strobe_v', 'strobe_last', 'strobe_states', 'strobe_states_red', 'dense_x', 'dense_states', 'z_end', 'z_end_red']
for mode, name in (('lift', 'lift_record_arrays.npz'), ('dur', 'duration_record_arrays.npz')):
    P = sorted(p for p in (H/'results'/mode).glob('*.pkl') if p.stat().st_size > 0)
    recs = [pickle.load(open(p, 'rb')) for p in P]
    out = {'idx': np.array([o['idx'] for o in recs])}
    for k in KEYS:
        if all(k in o['record'] for o in recs):
            out[k] = np.array([np.asarray(o['record'][k]) for o in recs])
    out['lyap'] = np.array([o['record'].get('lyap', [np.nan] * 3) for o in recs], float)
    if mode == 'lift':
        for k in ('shadow_dist', 'shadow_outfrac', 'shadow_x29_full', 'shadow_x29_red'):
            out[k] = np.array([o[k] for o in recs])
    np.savez_compressed(H/name, **out)
    print(name, {k: v.shape for k, v in out.items()})
