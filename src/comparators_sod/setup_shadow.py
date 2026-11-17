"""Builds shadow_swaps/: a copy of the continuation study engine (code, vendor, fixed protocol and addenda) with
bases.npz extended by the swapped bases and SOD12, the full-model census/continuation/audit results it needs as
references, and the new units' census records. The original shadow_study is only read."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import shutil, numpy as np
from pathlib import Path
H = PT.PB / 'sod_comparator_2026-11-15'; SRC = PT.PB / 'bundle_svd_check_2026-11-12/shadow_study'; DST = PT.w(H / 'shadow_swaps')   # work tree under OUTPUT_ROOT
NEW = {'MDu84': 'hybrid_bases.npz', 'MDu40': 'hybrid_bases.npz', 'SOD12': 'sod_bases.npz'}
DST.mkdir(exist_ok=True); (DST / 'logs').mkdir(exist_ok=True)
# the engine code is not copied: drive scripts run src/engine with STUDY_ROOT pointed at DST
for f in list(SRC.glob('*.json')) + list(SRC.glob('*.sha256')):
    if not (DST / f.name).exists(): shutil.copy2(f, DST / f.name)
b = dict(np.load(SRC / 'bases.npz'))
for u, f in NEW.items(): b[u] = np.load(H / f)[u]
np.savez(DST / 'bases.npz', **b)
for rel in ('results/census/FULL', 'results/continuation/FULL', 'results/event_audit/FULL', 'results/census/U12a'):
    if not (DST / rel).exists(): shutil.copytree(SRC / rel, DST / rel)
for f in SRC.glob('results/*root*'):
    if not (DST / 'results' / f.name).exists(): shutil.copy2(f, DST / 'results' / f.name)
for u in NEW:
    src = H / 'census' / u; n = len(list(src.glob('*.pkl'))); assert n == 255, (u, n)
    if not (DST / 'results/census' / u).exists(): shutil.copytree(src, DST / 'results/census' / u)
print('shadow_swaps ready:', sorted(p.name for p in (DST / 'results/census').iterdir()))
