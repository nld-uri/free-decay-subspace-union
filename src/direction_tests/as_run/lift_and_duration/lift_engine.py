"""Harness around the frozen census engine (code_archive_v1/src/engine, copied unchanged).
Sets STUDY_ROOT to a workspace copy of the study's protocol files and imports engine.py."""
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]          # workspace lift/
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[k] = '1'
os.environ['STUDY_ROOT'] = str(HERE / 'study')
os.environ['DATA_ROOT'] = str(HERE / 'data_unused')
os.environ['OUTPUT_ROOT'] = str(HERE / 'output_unused')
sys.path.insert(0, str(HERE / 'src' / 'engine' / 'code'))
import engine as E                                   # noqa: E402
gc = E.gc
PB = Path(__import__('os').environ['STUDY_WORKSPACE'])
AP = PB / 'apriori_comparator_2026-11-16'
BASIS_SRC = {'KRY12b': (AP/'apriori_bases.npz', 'KRY12b'), 'KRY12a': (AP/'apriori_bases.npz', 'KRY12a'),
             'MC12': (AP/'apriori_bases2.npz', 'MC12'), 'CB12': (AP/'apriori_bases3.npz', 'CB12'),
             'LP12': (AP/'apriori_bases3.npz', 'LP12'),
             'U12a': (PB/'bundle_svd_check_2026-11-12/ladder_bases.npz', 'U12a'),
             'MD12': (PB/'bundle_svd_check_2026-11-12/ladder_bases.npz', 'MD12'),
             'POD12': (PB/'bundle_svd_check_2026-11-12/ladder_bases.npz', 'POD12'),
             'MT12': (PB/'bundle_svd_check_2026-11-12/ladder_bases.npz', 'MT12'),
             'SOD12': (PB/'sod_comparator_2026-11-15/sod_bases.npz', 'SOD12')}
_cache = {}
def rom(unit):
    """Reduced model exactly as the census scripts build it: gc.galerkin_rom(full, basis)."""
    if unit not in _cache:
        full = E.model('FULL')[0]
        f, k = BASIS_SRC[unit]
        r = gc.galerkin_rom(full, np.load(f)[k]); _cache[unit] = r
    return _cache[unit]
import numpy as np  # noqa: E402
