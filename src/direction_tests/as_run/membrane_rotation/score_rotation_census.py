"""Track 5 scorer. Per-record scoring copied unchanged from run_membrane_benchmark.score_case
(sc.record_score('S5', ...), sc.pointwise_error, same FULL reference construction), but every row is
stored. Scores the stored stage-2 units (prefix 'stored:') and every rerun unit of bases_rot_<case>.npz.
Also stores the state distance (sc.state_distance, k = FULL period) for FULL-periodic records
and scores the sweep units of bases_sweep_<case>.npz (addendum 02). Writes records_scored.csv (one row per case, unit, amplitude index j, history)."""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, csv, pickle
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
S2 = Path(os.environ['STAGE2_DIR'])
sys.path.insert(0, str(S2))
import run_membrane_benchmark as rmb  # noqa: E402  (sets the engine paths)
an, sc = rmb.an, rmb.sc
from membrane_common import build_membrane_system  # noqa: E402

STORED = ['M9F3', 'M10F2', 'FP12', 'U12', 'BR12_so', 'BR12_fo', 'MD12', 'M10S2', 'CB12', 'POD12', 'MT12']
proto = json.load(open(S2 / 'membrane_protocol.json'))
A_hi = float(proto['A_hi'])
rows = []
for case in ('M1', 'M2'):
    mem = build_membrane_system(**proto['m_args'])
    full_sys = mem['sys_M1'] if case == 'M1' else mem['sys_M2']
    g_hat, n_dof = mem['g'], mem['n']
    cdir = S2 / f'census_{case}'

    def load_rec(p):
        r = pickle.load(open(p, 'rb'))['record']
        r['strobe_x'] = np.asarray(r['strobe_states'], float)[:, :n_dof] @ g_hat
        return r

    full_recs = [load_rec(p) for p in sorted((cdir / 'FULL').glob('*.pkl'))]
    assert len(full_recs) == 75
    cenF = {'records': full_recs, 'spec': {'grid': proto['grid']}}
    by = an.records_by_point(cenF)
    _, scale = an.census_table(cenF)
    ref = {'cen': cenF, 'groups': {j: an.cluster_point(rs, scale) for j, rs in by.items()},
           'x_ref': full_sys.x_ref, 'branches': [], 'scale': scale}
    rerun, P_of = [], {}
    for nm in (f'bases_rot_{case}.npz', f'bases_sweep_{case}.npz'):
        if (OUT / nm).exists():
            z = np.load(OUT / nm)
            rerun += list(z.files)
            P_of.update({u: z[u].shape[1] for u in z.files})
    for u in STORED + rerun:
        udir = cdir / u
        files = sorted(udir.glob('*.pkl'))
        if len(files) < 75:
            print(f'skip {case} {u}: {len(files)} records')
            continue
        red = {(r['j'], r['ic']): r for r in (load_rec(p) for p in files)}
        for rf in full_recs:
            rr = red[(rf['j'], rf['ic'])]
            s, why = sc.record_score('S5', ref, rf, rr)
            err = sc.pointwise_error(rf, rr, full_sys) if (s == 1.0 and sc.cls(rf) == ('P', 1)) else None
            cf = sc.cls(rf)
            sd = sc.state_distance(rf, rr, ref['x_ref'], cf[1]) if isinstance(cf, tuple) else None
            rows.append(dict(case=case, unit=('stored:' + u) if u in STORED else u,
                             family=(u.rsplit('_P', 1)[0] if u.startswith('SW_') else u.split('__')[0]),
                             variant=(('P' + u.rsplit('_P', 1)[1]) if u.startswith('SW_') else (u.split('__')[1] if '__' in u else ('stored' if u in STORED else 'invariant'))),
                             P=12 if u in STORED else P_of[u], j=rf['j'], ic=rf['ic'], A=rf['A'], hi=int(rf['A'] >= A_hi),
                             full=rf['type'], red=rr['type'], red_type_orig=rr.get('type_orig', ''),
                             score='' if s is None else s, why=str(why), err='' if err is None else err,
                             state_distance='' if sd is None else sd,
                             red_period=rr.get('period', ''), red_lyap=rr.get('lyap', ''), red_mult_max=rr.get('mult_max', ''),
                             red_wall_s=rr.get('wall', ''), full_wall_s=rf.get('wall', '')))
keys = list(rows[0])
with open(OUT / 'records_scored.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
print('rows', len(rows), 'units', len({(r['case'], r['unit']) for r in rows}))
