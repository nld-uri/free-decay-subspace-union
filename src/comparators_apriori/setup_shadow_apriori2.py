"""Adds the free-plus-pinned, Craig-Bampton and Milman-Chu bases (internal LP12, CB12, MC12) to shadow_apriori/:
bases.npz extended and their five-history census records copied in. Existing content is not changed."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import shutil, numpy as np
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; DST = PT.w(H / 'shadow_apriori')   # work tree under OUTPUT_ROOT, built first by setup_shadow_apriori.py
NEW = {'LP12': 'apriori_bases3.npz', 'CB12': 'apriori_bases3.npz', 'MC12': 'apriori_bases2.npz'}
b = dict(np.load(DST / 'bases.npz')); old = {k: v.copy() for k, v in b.items()}
for u, f in NEW.items(): b[u] = np.load(H / f)[u]
assert all(np.array_equal(b[k], old[k]) for k in old)
np.savez(DST / 'bases.npz', **b)
for u in NEW:
    src = H / 'census' / u; n = len(list(src.glob('*.pkl'))); assert n == 255, (u, n)
    if not (DST / 'results/census' / u).exists(): shutil.copytree(src, DST / 'results/census' / u)
print('shadow_apriori units:', sorted(p.name for p in (DST / 'results/census').iterdir()))
