"""Builds shadow_apriori/: a copy of the continuation study engine (code, vendor, fixed protocol and addenda) taken from
sod_comparator_2026-11-15/shadow_swaps, with bases.npz extended by the explicit-shape bases, the full-model
census/continuation/audit references, and the new units' census records. The source workspace is only read."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import shutil, numpy as np
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; SRC = PT.PB / 'sod_comparator_2026-11-15/shadow_swaps'; DST = PT.w(H / 'shadow_apriori')   # work tree under OUTPUT_ROOT
NEW = ['KRY12b', 'KRY12a']
DST.mkdir(exist_ok=True); (DST / 'logs').mkdir(exist_ok=True)
# the engine code is not copied: drive scripts run src/engine with STUDY_ROOT pointed at DST
for f in list(SRC.glob('*.json')) + list(SRC.glob('*.sha256')):
    if not (DST / f.name).exists(): shutil.copy2(f, DST / f.name)
b = dict(np.load(SRC / 'bases.npz')); a = np.load(H / 'apriori_bases.npz')
for u in NEW: b[u] = a[u]
np.savez(DST / 'bases.npz', **b)
for rel in ('results/census/FULL', 'results/continuation/FULL', 'results/event_audit/FULL'):
    if not (DST / rel).exists(): shutil.copytree(SRC / rel if (SRC / rel).exists() else PT.STUDY / rel, DST / rel)   # stored shadow trees keep continuation and audit only; the FULL census is the study's
for f in SRC.glob('results/*root*'):
    if not (DST / 'results' / f.name).exists(): shutil.copy2(f, DST / 'results' / f.name)
for u in NEW:
    src = H / 'census' / u; n = len(list(src.glob('*.pkl'))); assert n == 255, (u, n)
    if not (DST / 'results/census' / u).exists(): shutil.copytree(src, DST / 'results/census' / u)
print('shadow_apriori ready:', sorted(p.name for p in (DST / 'results/census').iterdir()))
