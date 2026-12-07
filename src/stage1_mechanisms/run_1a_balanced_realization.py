"""Stage 1, Experiment 1A: Friswell-Penny-Garvey (1996) balanced-realization comparators (BR12_fo, BR12_so).
Builds 12-DOF Galerkin bases from the linear plant with inputs [b, g] and output g^T x,
inspects geometric alignment with the resolvent family {K^-1 g, g, K g}, and scores on the
exact 5-history study census at 2.05 w1, 1.03 w3, and 1.03 w2.
"""
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import hashlib
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.linalg as sl

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[0]))
import paths as PT
H = PT.out('stage1_mechanisms')
PB = PT.PB
ST = PT.STUDY
SD = PT.SOD
sys.path.insert(0, str(PT.ENGINE_CODE))
sys.path.insert(0, str(PT.ENGINE_VENDOR))
import engine as E
import analyze_results as AR
import score_numeric as sc

gc = E.gc
PR = json.load(open(SD / 'transfer_protocol.json'))


def sym(M):
    return 0.5 * (M + M.T)


def pos_sqrt(M, tol=1e-14):
    w, V = np.linalg.eigh(sym(M))
    keep = w > tol * max(w.max(), 1e-30)
    return V[:, keep] * np.sqrt(w[keep])


def build_br12_bases():
    N = 40
    K = np.diag(np.full(N, 2.0176)) - np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1)
    w = np.sqrt(np.linalg.eigvalsh(K))
    al = 0.02 * w[0] * w[2] / (w[0] + w[2])
    be = 0.02 / (w[0] + w[2])
    C = al * np.eye(N) + be * K
    g = np.eye(N)[:, 28]
    b = np.eye(N)[:, 20]

    Z = np.zeros((N, N))
    I = np.eye(N)
    A = np.block([[Z, I], [-K, -C]])
    B_in = np.vstack([np.zeros((N, 2)), np.column_stack([b, g])])
    C_out = np.hstack([g[None, :], np.zeros((1, N))])

    Wc = sym(sl.solve_continuous_lyapunov(A, -B_in @ B_in.T))
    Wo = sym(sl.solve_continuous_lyapunov(A.T, -C_out.T @ C_out))

    Lc = pos_sqrt(Wc)
    Lo = pos_sqrt(Wo)
    U, hsv, Vt = np.linalg.svd(Lo.T @ Lc, full_matrices=False)
    T_bal = Lc @ Vt.T @ np.diag(1.0 / np.sqrt(hsv))

    # First-order 24-state -> 12-DOF displacement subspace via SVD of displacement block
    U_disp, s_disp, _ = np.linalg.svd(T_bal[:N, :24], full_matrices=False)
    BR12_fo = U_disp[:, :12]

    # Second-order position-Gramian balancing: Wc_qq, Wo_qq
    Wc_q = sym(Wc[:N, :N])
    Wo_q = sym(Wo[:N, :N])
    Lcq = pos_sqrt(Wc_q)
    Loq = pos_sqrt(Wo_q)
    Uq, hsv_q, Vtq = np.linalg.svd(Loq.T @ Lcq, full_matrices=False)
    Tq = Lcq @ Vtq.T @ np.diag(1.0 / np.sqrt(hsv_q))
    Q_so, R_so = np.linalg.qr(Tq[:, :12])
    assert Q_so.shape == (N, 12) and np.allclose(Q_so.T @ Q_so, np.eye(12), atol=1e-12)
    BR12_so = Q_so

    # Diagnostics vs resolvent shapes & existing bases
    Kig = np.linalg.solve(K, g)
    Kg = K @ g
    L = np.load(PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz')
    AP = np.load(PB / 'apriori_comparator_2026-11-16/apriori_bases.npz')
    res = lambda Q, v: float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))
    lev29 = lambda Q: float(np.sum((Q[28, :]) ** 2))
    ang = lambda Q, R: [float(x) for x in np.degrees(sl.subspace_angles(Q, R))[::-1]]

    diag = {
        'hsv_top30': [float(x) for x in hsv[:30]],
        'hsv_q_top20': [float(x) for x in hsv_q[:20]],
        's_disp_24': [float(x) for x in s_disp],
        'BR12_fo': {
            'lev29': lev29(BR12_fo),
            'res_Kinv_g': res(BR12_fo, Kig),
            'res_g': res(BR12_fo, g),
            'res_Kg': res(BR12_fo, Kg),
            'max_angle_to_KRY12b_deg': max(ang(BR12_fo, AP['KRY12b'])),
            'angles_to_KRY12b_deg': ang(BR12_fo, AP['KRY12b']),
            'angles_to_U12a_deg': ang(BR12_fo, L['U12a']),
        },
        'BR12_so': {
            'lev29': lev29(BR12_so),
            'res_Kinv_g': res(BR12_so, Kig),
            'res_g': res(BR12_so, g),
            'res_Kg': res(BR12_so, Kg),
            'max_angle_to_KRY12b_deg': max(ang(BR12_so, AP['KRY12b'])),
            'angles_to_KRY12b_deg': ang(BR12_so, AP['KRY12b']),
            'angles_to_U12a_deg': ang(BR12_so, L['U12a']),
        },
    }
    np.savez(H / 'br12_bases.npz', BR12_fo=BR12_fo, BR12_so=BR12_so)
    return {'BR12_fo': BR12_fo, 'BR12_so': BR12_so}, diag


def run_census_job(task):
    tag, om, unit, ic, js, base_path, out_root = task
    E.OM = float(om)
    Q = np.load(base_path)[unit]
    full, _ = E.model('FULL')
    rom = gc.galerkin_rom(full, Q)
    Q = rom.Phi
    carry = None
    for j in js:
        p = Path(out_root) / tag / unit / f'{ic}_{j:02d}.pkl'
        if p.exists():
            carry = pickle.load(open(p, 'rb'))['carry']
            continue
        z0 = carry if ic in ('up', 'down') and carry is not None else E.initial(Q, ic, j)
        r, carry = E.census_record(rom, Q, ic, j, z0)
        E.save(p, {'record': r, 'carry': carry, 'unit': unit, 'tag': tag})
    return tag, unit, ic, len(js)


def summarize(rows):
    s = [r for r in rows if r['score'] is not None]
    lo = [r for r in s if r['A'] < 50]
    hi = [r for r in s if r['A'] >= 50]
    hp = [r for r in hi if r['full'].startswith('P') and r['full'][1:].isdigit()]
    fa = [r for r in s if r['full'] in ('CH', 'QP')]
    e = [r['err'] for r in rows if r.get('err') is not None]
    m = lambda x: float(np.mean([r['score'] for r in x])) if x else None
    return dict(
        tau=m(s),
        n=len(s),
        full_matches=sum(x['score'] == 1 for x in s),
        tau_lo=m(lo),
        tau_hi=m(hi),
        n_hp=len(hp),
        spur=sum(r['red'] in ('CH', 'QP', 'UND') for r in hp),
        ch=sum(r['red'] == 'CH' for r in hp),
        n_fa=len(fa),
        fa_matched=sum(r['score'] == 1 for r in fa),
        rom_ap_hi=sum(r['red'] in ('CH', 'QP', 'UND') for r in hi),
        n_hi=len(hi),
        med_err=float(np.median(e)) if e else None,
        n_err=len(e),
    )


def load_full_ref(tag, om):
    if tag == 'w_main':
        cenF = AR.census('FULL')
        return cenF['records'], AR.reference(cenF, [])
    F = [pickle.load(open(p, 'rb'))['record'] for p in sorted((SD / 'transfer' / tag / 'FULL').glob('*.pkl'))]
    cen = {'records': F, 'spec': {'grid': E.GRID}}
    return F, AR.reference(cen, [])


def score_scoped(units, out_root):
    full_sys, _ = E.model('FULL')
    freqs = [('w_main', E.PLAN['Om']), ('w3', PR['frequencies']['w3']), ('w2', PR['frequencies']['w2'])]
    ap_main = json.load(open(PB / 'apriori_comparator_2026-11-16/apriori_scores.json'))
    ap_tr = json.load(open(PB / 'apriori_comparator_2026-11-16/apriori_transfer_scores.json'))
    out = {}
    for tag, om in freqs:
        F, ref = load_full_ref(tag, om)
        E.OM = float(om)
        tag_out = {}
        for u in units:
            red = {(r['j'], r['ic']): r for r in (pickle.load(open(p, 'rb'))['record'] for p in sorted((Path(out_root) / tag / u).glob('*.pkl')))}
            rows = []
            for rf in F:
                rr = red.get((rf['j'], rf['ic']))
                if rr is None:
                    continue
                s, why = sc.record_score('S5', ref, rf, rr)
                err = sc.pointwise_error(rf, rr, full_sys) if (s == 1.0 and sc.cls(rf) == ('P', 1)) else None
                rows.append(dict(j=rf['j'], ic=rf['ic'], A=rf['A'], full=rf['type'], red=rr['type'], score=s, err=err))
            d_u = dict(rows=rows, rest=summarize([r for r in rows if r['ic'] == 'rest']), n_records=len(red))
            if len(red) == 255:
                d_u.update(all=summarize(rows), held=summarize([r for r in rows if r['ic'] != 'rest']))
            tag_out[u] = d_u
        for u in ('KRY12b', 'LP12', 'U12a', 'KRY12a', 'MD12', 'CB12', 'MC12', 'POD12', 'MT12'):
            src_rows = ap_main[u]['rows'] if tag == 'w_main' else ap_tr[tag][u]['rows']
            d_ref = dict(rows=src_rows, rest=summarize([r for r in src_rows if r['ic'] == 'rest']), all=summarize(src_rows), n_records=len(src_rows))
            tag_out[u] = d_ref
        # R relative to U12a (use all records if 5-history complete, else rest records)
        for scope in ('all', 'rest'):
            u_rows = tag_out['U12a']['rows'] if scope == 'all' else [r for r in tag_out['U12a']['rows'] if r['ic'] == 'rest']
            u_err = {(r['j'], r['ic']): r['err'] for r in u_rows if r.get('err') is not None}
            for u in units:
                b_rows = tag_out[u]['rows'] if scope == 'all' else [r for r in tag_out[u]['rows'] if r['ic'] == 'rest']
                b_err = {(r['j'], r['ic']): r['err'] for r in b_rows if r.get('err') is not None}
                c = sorted(set(u_err) & set(b_err))
                tag_out[u][f'R_U12a_over_this_{scope}'] = float(np.median([u_err[k] for k in c]) / np.median([b_err[k] for k in c])) if c else None
        out[tag] = {u: {k: v for k, v in d.items() if k != 'rows'} for u, d in tag_out.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--geom-only', action='store_true')
    ap.add_argument('--mode', choices=('scoped', 'full'), default='scoped')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    bases, diag = build_br12_bases()
    print('=== GEOMETRY & RESOLVENT ALIGNMENT ===')
    print(json.dumps(diag, indent=2))
    if args.geom_only:
        json.dump({'geometry': diag}, open(H / 'results_1a_br12_geom.json', 'w'), indent=2)
        return

    base_path = str(H / 'br12_bases.npz')
    out_root = str(H / 'census_1a')
    freqs = [('w_main', E.PLAN['Om']), ('w3', PR['frequencies']['w3']), ('w2', PR['frequencies']['w2'])]
    n = len(E.GRID)
    jobs = []
    # Put sequential up/down jobs first so workers overlap them with chunked rest/rand jobs
    for tag, om in freqs:
        if args.mode == 'scoped' and tag != 'w_main':
            continue
        for u in ('BR12_fo', 'BR12_so'):
            jobs.append((tag, om, u, 'up', list(range(n)), base_path, out_root))
            jobs.append((tag, om, u, 'down', list(range(n - 1, -1, -1)), base_path, out_root))
    for tag, om in freqs:
        ics = ('rest', 'rand1', 'rand2') if (args.mode == 'full' or tag == 'w_main') else ('rest',)
        for j in range(n - 1, -1, -4):
            for u in ('BR12_fo', 'BR12_so'):
                for ic in ics:
                    jobs.append((tag, om, u, ic, list(range(max(0, j - 3), j + 1)), base_path, out_root))
    print(f'Launching {len(jobs)} census jobs (mode={args.mode}) with {args.workers} workers...', flush=True)
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        from concurrent.futures import as_completed
        futs = [ex.submit(run_census_job, jb) for jb in jobs]
        for fut in as_completed(futs):
            tag_f, u_f, ic_f, nj_f = fut.result()
            done_cnt += 1
            if done_cnt % 8 == 0 or done_cnt == len(jobs):
                el = time.time() - t0
                eta = el * (len(jobs) - done_cnt) / done_cnt
                print(f'  progress: {done_cnt}/{len(jobs)} jobs ({el:.1f}s elapsed, est {eta:.0f}s left)', flush=True)
    scores = score_scoped(['BR12_fo', 'BR12_so'], out_root)
    payload = {'geometry': diag, 'mode': args.mode, 'scores': scores, 'elapsed_s': time.time() - t0}
    json.dump(payload, open(H / 'results_1a_br12.json', 'w'), indent=2)
    print(f'\n=== 1A SCOPED CENSUS COMPLETE IN {payload["elapsed_s"]:.1f}s ===')
    print('\n[w_main FULL 5-HISTORY TABLE 1 METRICS]')
    for u in ('KRY12b', 'LP12', 'U12a', 'KRY12a', 'BR12_so', 'BR12_fo', 'MD12', 'CB12', 'MC12', 'POD12', 'MT12'):
        d = scores['w_main'][u]['all']
        print(f"  {u:8s} tau={d['tau']:.4f} hi={d['tau_hi']:.3f} spur={d['spur']:2d}/{d['n_hp']} realAp={d['fa_matched']:2d}/{d['n_fa']} medErr={d['med_err']:.4f}")
    for tag in ('w_main', 'w3', 'w2'):
        print(f'\n[{tag} REST HISTORY]')
        for u in ('KRY12b', 'U12a', 'BR12_so', 'BR12_fo', 'MD12', 'CB12', 'MC12', 'POD12', 'MT12'):
            d = scores[tag][u]['rest']
            print(f"  {u:8s} tau={d['tau']:.4f} spur={d['spur']:2d}/{d['n_hp']} realAp={d['fa_matched']}/{d['n_fa']} medErr={d['med_err']:.4f}")


if __name__ == '__main__':
    main()
