"""Track 6 held-out scorer. Per-record scoring copied without change of logic from track 5's
score_rotation_census.py (itself copied from run_membrane_benchmark.score_case: sc.record_score('S5', ...),
sc.pointwise_error, sc.state_distance, same FULL reference construction), with the FULL reference taken from the
held-out census at Omega = 1.10 w7. Writes holdout_records_scored.csv (one row per case, unit, j, history) and
holdout_full_types.csv.
Usage: python score_holdout.py <S2 dir> <out dir>"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, csv, pickle
from pathlib import Path
import numpy as np

S2 = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(S2))
sys.dont_write_bytecode = True
import run_membrane_benchmark as rmb  # noqa: E402
an, sc = rmb.an, rmb.sc
from membrane_common import build_membrane_system  # noqa: E402

proto = json.load(open(S2 / 'membrane_protocol.json'))
A_hi = float(proto['A_hi'])
rows, frows = [], []
for case in ('M1', 'M2'):
    mem = build_membrane_system(**proto['m_args'])
    Om = 1.10 * float(mem['w'][6])
    full_sys = mem['sys_M1'] if case == 'M1' else mem['sys_M2']
    g_hat, n_dof = mem['g'], mem['n']
    cdir = S2 / f'census_{case}'

    def load_rec(p):
        r = pickle.load(open(p, 'rb'))['record']
        r['strobe_x'] = np.asarray(r['strobe_states'], float)[:, :n_dof] @ g_hat
        return r

    fpaths = sorted((cdir / 'FULL').glob('*.pkl'))
    if len(fpaths) < 75:
        print(f'{case}: FULL has {len(fpaths)} records; skipped'); continue
    full_recs = [load_rec(p) for p in fpaths]
    assert all(abs(r['Om'] - Om) < 1e-12 for r in full_recs), 'FULL records not at 1.10 w7'
    for r in full_recs:
        frows.append(dict(case=case, j=r['j'], ic=r['ic'], A=r['A'], hi=int(r['A'] >= A_hi), type=r['type'],
                          type_orig=r.get('type_orig', ''), period=r.get('period', ''), lyap=r.get('lyap', ''), wall_s=r.get('wall', '')))
    cenF = {'records': full_recs, 'spec': {'grid': proto['grid']}}
    by = an.records_by_point(cenF)
    _, scale = an.census_table(cenF)
    ref = {'cen': cenF, 'groups': {j: an.cluster_point(rs, scale) for j, rs in by.items()},
           'x_ref': full_sys.x_ref, 'branches': [], 'scale': scale}
    ulist = []
    for tag in ('holdout', 'holdext'):  # verdict units, then the extension units (addendum_02_extension.md)
        if (OUT / f'bases_{tag}_{case}.npz').exists():
            ulist += [(tag, u) for u in np.load(OUT / f'bases_{tag}_{case}.npz').files]
    for tag, u in ulist:
        files = sorted((cdir / u).glob('*.pkl'))
        if len(files) < 75:
            print(f'skip {case} {u}: {len(files)} records'); continue
        red = {(r['j'], r['ic']): r for r in (load_rec(p) for p in files)}
        fam, P = u[3:].rsplit('_P', 1)
        for rf in full_recs:
            rr = red[(rf['j'], rf['ic'])]
            assert abs(rr['Om'] - Om) < 1e-12
            s, why = sc.record_score('S5', ref, rf, rr)
            err = sc.pointwise_error(rf, rr, full_sys) if (s == 1.0 and sc.cls(rf) == ('P', 1)) else None
            cf = sc.cls(rf)
            sd = sc.state_distance(rf, rr, ref['x_ref'], cf[1]) if isinstance(cf, tuple) else None
            rows.append(dict(case=case, unit=u, set=tag, family=fam, P=int(P), j=rf['j'], ic=rf['ic'], A=rf['A'], hi=int(rf['A'] >= A_hi),
                             full=rf['type'], red=rr['type'], red_type_orig=rr.get('type_orig', ''),
                             score='' if s is None else s, why=str(why), err='' if err is None else err,
                             state_distance='' if sd is None else sd,
                             red_period=rr.get('period', ''), red_lyap=rr.get('lyap', ''), red_mult_max=rr.get('mult_max', ''),
                             red_wall_s=rr.get('wall', ''), full_wall_s=rf.get('wall', '')))
with open(OUT / 'holdout_full_types.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(frows[0])); wr.writeheader(); wr.writerows(frows)
if rows:
    with open(OUT / 'holdout_records_scored.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
print('full rows', len(frows), 'rows', len(rows), 'units', len({(r['case'], r['unit']) for r in rows}))
