"""Design probe: FULL model only, rest history, six amplitudes, at candidate forcing frequencies.
No reduced model is run here, so the choice of transfer frequencies cannot depend on any comparison outcome."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, pickle, json, numpy as np
from pathlib import Path
H = PT.PB / 'sod_comparator_2026-11-15'; ST = PT.PB / 'fix_exploration_2026-11-10/full_revised_study'
sys.path.insert(0, str(PT.ENGINE_CODE)); import engine as E
K = np.diag(np.full(40, 2.0176)) - np.diag(np.ones(39), 1) - np.diag(np.ones(39), -1); w = np.sqrt(np.linalg.eigvalsh(K))
CAND = {'2.00w1': 2.00 * w[0], '2.10w1': 2.10 * w[0], '1.03w3': 1.03 * w[2], '1.03w2': 1.03 * w[1], '0.97w4': 0.97 * w[3]}
full, Q = E.model('FULL')
for tag, om in CAND.items():
    E.OM = om; out = []
    for j in (0, 12, 24, 36, 44, 50):
        path = PT.w(H / 'probe') / tag / f'rest_{j:02d}.pkl'
        if path.exists(): r = pickle.load(open(path, 'rb'))['record']
        else:
            r, carry = E.census_record(full, Q, 'rest', j, np.zeros(80)); E.save(path, {'record': r, 'om': om})
        out.append(f"A={E.GRID[j]:.3g}:{r['type']}")
    print(f"{tag} Om={om:.4f}  " + '  '.join(out), flush=True)
