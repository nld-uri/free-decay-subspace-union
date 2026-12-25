"""Engine check before production (not a test result): recompute the rest records j = 38..41 of the stored M9F3 (KRY12b) census
with the engine copy and the track-7 runner's code path; compare record type and final strobe state with the stored pickles."""
import os, sys, pickle, csv, numpy as np
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']: os.environ[k] = '1'
from pathlib import Path
H = Path(__file__).resolve().parent; ST = H.parent / 'engine_copy/full_revised_study'
sys.path.insert(0, str(ST / 'code')); import engine as E; gc = E.gc
T = Path(__import__('os').environ['STUDY_WORKSPACE'])
Q0 = dict(np.load(T / 'apriori_comparator_2026-11-16/apriori_bases.npz'))['KRY12b']
full = E.model('FULL')[0]; rom = gc.galerkin_rom(full, Q0); Q = rom.Phi
rows = []
for j in (int(a) for a in sys.argv[1:]):
    d = pickle.load(open(T / f'apriori_comparator_2026-11-16/census/KRY12b/rest_{j:02d}.pkl', 'rb'))
    r, _ = E.census_record(rom, Q, 'rest', j, E.initial(Q, 'rest', j))
    rows.append(dict(file=f'rest_{j:02d}.pkl', stored_type=d['record']['type'], recomputed_type=r['type'],
                     max_abs_diff_strobe_last=float(np.max(np.abs(np.asarray(d['record']['strobe_last']) - np.asarray(r['strobe_last'])))),
                     stored_wall_s=round(float(d['record']['wall']), 3), recomputed_wall_s=round(float(r['wall']), 3)))
with open(H / 'repro_check_M9F3_rest.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); [w.writerow(x) for x in rows]
for x in rows: print(x)
