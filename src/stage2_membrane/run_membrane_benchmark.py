"""Stage 2 (Branch B): Full 11-basis P=12 benchmark on 2D Q1 FE Square Membrane (N=36, M != I)
for Case M1 (Rayleigh damping) and Case M2 (non-proportional local dashpot at (2, 5)).
Saves atomic per-record .pkl checkpoints, scores with exact Study C rules, and writes
results_stage2.json.
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import hashlib
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[0]))
import paths as PT
H = PT.out('stage2_membrane')
sys.path.insert(0, str(PT.ENGINE_CODE))
sys.path.insert(0, str(PT.ENGINE_VENDOR))
import transient_numeric as tn  # noqa: E402
import analysis_numeric as an  # noqa: E402
import score_numeric as sc  # noqa: E402

from membrane_common import build_membrane_system, build_all_P_bases, gc  # noqa: E402


def compact_record(raw, Q, n_full, ic, j):
    keep = ['type', 'A', 'Om', 'n_set', 'n_samp', 'wall', 'period', 'mult_max', 'lyap', 'rho_peak', 'confirm']
    r = {k: raw[k] for k in keep if k in raw}
    r.update(ic=ic, j=j)
    P = Q.shape[1]
    if 'section' in raw:
        sec = np.asarray(raw['section'])
        S_full = np.hstack([sec[:, :P] @ Q.T, sec[:, P:] @ Q.T])
        r['strobe_states'] = S_full[-300:].astype(np.float32)
        r['strobe_states_red'] = sec[-300:].astype(np.float32)
    if 'dense' in raw:
        d = np.asarray(raw['dense'])
        D_full = np.hstack([d[:, :P] @ Q.T, d[:, P:] @ Q.T])
        r['dense_states'] = D_full.astype(np.float32)
    if raw.get('z_end') is not None:
        ze = np.asarray(raw['z_end'])
        r['z_end_red'] = ze
        r['z_end'] = np.r_[Q @ ze[:P], Q @ ze[P:]]
    return r


def run_job(task):
    case_name, unit, ic, js, proto, bases_file = task
    m_args = proto['m_args']
    mem = build_membrane_system(**m_args)
    full = mem['sys_M1'] if case_name == 'M1' else mem['sys_M2']
    n_full = mem['n']
    Om = float(proto['Om'])
    grid = proto['grid']
    cfg = proto['census']

    if unit == 'FULL':
        Q = np.eye(n_full)
        sysm = full
    else:
        Q_in = np.load(bases_file)[unit]
        sysm = gc.galerkin_rom(full, Q_in)
        Q = sysm.Phi

    carry = None
    for j in js:
        out_p = H / f'census_{case_name}' / unit / f'{ic}_{j:02d}.pkl'
        if out_p.exists():
            carry = pickle.load(open(out_p, 'rb'))['carry']
            continue
        z0 = carry if (ic in ('up', 'down') and carry is not None) else np.zeros(2 * sysm.n)
        t0 = time.time()
        raw = gc.settle_and_classify(
            sysm, z0, float(grid[j]), Om, seed=j,
            n_set=cfg['n_set'], n_samp=cfg['n_samp'], n_lyap=cfg['n_lyap'],
            rtol=cfg['rtol'], atol=cfg['atol'], mmax=cfg['mmax'],
            per_tol=cfg['per_tol'], lam_chaos=cfg['lam_chaos'], lam_qp=cfg['lam_qp'],
            n_dense=32, dense_per=8,
        )
        if raw.get('type') == 'DIV':
            raise RuntimeError(f'DIV on {case_name} {unit} {ic} j={j}')
        carry = raw.get('z_end', z0).copy()
        r = compact_record(raw, Q, n_full, ic, j)
        if r['type'] in ('QP', 'CH', 'UND'):
            rr = {'A': r['A'], 'Om': Om, 'z_end': r['z_end_red'], 'strobe_states': r['strobe_states_red']}
            chk = tn.check_record(sysm, rr, cfg['n_lyap'])
            r['transient_check'] = chk
            if chk.get('slow_transient'):
                r['type_orig'] = r['type']
                r['type'] = 'P1'
        r['wall'] = time.time() - t0
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix('.pkl.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump({'record': r, 'carry': carry, 'unit': unit, 'case': case_name}, f, protocol=4)
        os.replace(tmp, out_p)
    return case_name, unit, ic, len(js)


def score_case(case_name, units, proto):
    mem = build_membrane_system(**proto['m_args'])
    full_sys = mem['sys_M1'] if case_name == 'M1' else mem['sys_M2']
    g_hat = mem['g']
    n_dof = mem['n']
    cdir = H / f'census_{case_name}'

    def load_rec(p):
        r = pickle.load(open(p, 'rb'))['record']
        r['strobe_x'] = np.asarray(r['strobe_states'], float)[:, :n_dof] @ g_hat
        return r

    load_u = lambda u: {(r['j'], r['ic']): r for r in (load_rec(p) for p in sorted((cdir / u).glob('*.pkl')))}
    full_recs = [load_rec(p) for p in sorted((cdir / 'FULL').glob('*.pkl'))]
    cenF = {'records': full_recs, 'spec': {'grid': proto['grid']}}
    by = an.records_by_point(cenF)
    _, scale = an.census_table(cenF)
    ref = {'cen': cenF, 'groups': {j: an.cluster_point(rs, scale) for j, rs in by.items()}, 'x_ref': full_sys.x_ref, 'branches': [], 'scale': scale}

    A_hi = float(proto['A_hi'])
    case_out = {'n_full': len(full_recs), 'full_types_hi': {}, 'units': {}}
    hi_full = [r for r in full_recs if r['A'] >= A_hi]
    for r in hi_full:
        case_out['full_types_hi'][r['type']] = case_out['full_types_hi'].get(r['type'], 0) + 1

    raw_rows = {}
    for u in units:
        if u == 'FULL':
            continue
        red = load_u(u)
        rows = []
        for rf in full_recs:
            rr = red[(rf['j'], rf['ic'])]
            s, why = sc.record_score('S5', ref, rf, rr)
            err = sc.pointwise_error(rf, rr, full_sys) if (s == 1.0 and sc.cls(rf) == ('P', 1)) else None
            rows.append(dict(j=rf['j'], ic=rf['ic'], A=rf['A'], full=rf['type'], red=rr['type'], score=s, err=err))
        raw_rows[u] = rows
        sc_rows = [r for r in rows if r['score'] is not None]
        lo_rows = [r for r in sc_rows if r['A'] < A_hi]
        hi_rows = [r for r in sc_rows if r['A'] >= A_hi]
        hp = [r for r in hi_rows if r['full'].startswith('P') and r['full'][1:].isdigit()]
        fa = [r for r in sc_rows if r['full'] in ('CH', 'QP')]
        errs = [r['err'] for r in rows if r['err'] is not None]
        case_out['units'][u] = {
            'tau': float(np.mean([r['score'] for r in sc_rows])),
            'n_scored': len(sc_rows),
            'full_matches': sum(r['score'] == 1.0 for r in sc_rows),
            'tau_lo': float(np.mean([r['score'] for r in lo_rows])),
            'tau_hi': float(np.mean([r['score'] for r in hi_rows])),
            'n_hp_hi': len(hp),
            'spur': sum(r['red'] in ('CH', 'QP', 'UND') for r in hp),
            'spur_ch': sum(r['red'] == 'CH' for r in hp),
            'n_fa': len(fa),
            'fa_matched': sum(r['score'] == 1.0 for r in fa),
            'med_err': float(np.median(errs)) if errs else None,
            'n_err': len(errs),
        }
    # Pairwise R relative to U12 on common matched P1 records
    u12_err = {(r['j'], r['ic']): r['err'] for r in raw_rows['U12'] if r['err'] is not None}
    for u in units:
        if u == 'FULL':
            continue
        b_err = {(r['j'], r['ic']): r['err'] for r in raw_rows[u] if r['err'] is not None}
        c = sorted(set(u12_err) & set(b_err))
        case_out['units'][u]['R_U12_over_this'] = float(np.median([u12_err[k] for k in c]) / np.median([b_err[k] for k in c])) if c else None
        case_out['units'][u]['Nc_U12'] = len(c)
    return case_out


def main():
    t0 = time.time()
    m_args = dict(ne=7, spring_ij=(4, 5), force_ij=(2, 3), damper_ij=(2, 5), cd_hat=1.174, k2=0.4, k3=1.0)
    mem = build_membrane_system(**m_args)
    A_grid = [float(x) for x in np.geomspace(10.0, 6000.0, 25)]
    A_hi = 100.0  # j = 9..24 (16 amplitudes >= 100 -> 48 records across 3 histories)
    Om = 1.85 * float(mem['w'][0])

    proto = {
        'system': '2D_Q1_FE_square_membrane_7x7_36dof',
        'm_args': m_args,
        'P': 12,
        'Om': Om,
        'grid': A_grid,
        'A_hi': A_hi,
        'histories': ['rest', 'up', 'down'],
        'census': {
            'n_set': 1000, 'n_samp': 300, 'n_lyap': 800,
            'rtol': 1e-9, 'atol': 1e-11, 'mmax': 32, 'per_tol': 1e-6,
            'lam_chaos': 0.01, 'lam_qp': 0.003,
        },
        'decay_energy': 4000.0,
    }
    proto_path = H / 'membrane_protocol.json'
    proto_bytes = json.dumps(proto, indent=2).encode()
    proto_path.write_bytes(proto_bytes)
    proto_hash = hashlib.sha256(proto_bytes).hexdigest()
    (H / 'membrane_protocol.sha256').write_text(proto_hash + '\n')
    print(f'Froze membrane_protocol.json (sha256={proto_hash[:12]}...), Om={Om:.4f}, 25 amps [{A_grid[0]:.1f}..{A_grid[-1]:.1f}], A_hi={A_hi}')

    # Build bases for M1 (Rayleigh) and M2 (Non-proportional dashpot)
    bases_files = {}
    geom_all = {}
    decay_all = {}
    for cname, sname in (('M1', 'sys_M1'), ('M2', 'sys_M2')):
        bases, geom, dec = build_all_P_bases(mem, mem[sname], energy_scale=proto['decay_energy'], P=12)
        bf = H / f'bases_{cname}.npz'
        np.savez(bf, **bases)
        bases_files[cname] = str(bf)
        geom_all[cname] = geom
        decay_all[cname] = dec

    units = ['FULL', 'M9F3', 'M10F2', 'FP12', 'U12', 'BR12_so', 'BR12_fo', 'MD12', 'M10S2', 'CB12', 'POD12', 'MT12']
    n = len(A_grid)
    jobs = []
    # Queue sequential up/down chains first so workers overlap them seamlessly
    for cname in ('M1', 'M2'):
        for u in units:
            jobs.append((cname, u, 'up', list(range(n)), proto, bases_files[cname]))
            jobs.append((cname, u, 'down', list(range(n - 1, -1, -1)), proto, bases_files[cname]))
    for j in range(n - 1, -1, -5):
        for cname in ('M1', 'M2'):
            for u in units:
                jobs.append((cname, u, 'rest', list(range(max(0, j - 4), j + 1)), proto, bases_files[cname]))

    print(f'Running 2D FE membrane benchmark: {len(jobs)} jobs (2 cases x 12 models x 75 records = 1800 records) on 8 workers...', flush=True)
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_job, jb) for jb in jobs]
        for fut in as_completed(futs):
            fut.result()
            done_cnt += 1
            if done_cnt % 12 == 0 or done_cnt == len(jobs):
                el = time.time() - t0
                eta = el * (len(jobs) - done_cnt) / done_cnt
                print(f'  progress: {done_cnt}/{len(jobs)} jobs ({el:.1f}s elapsed, est {eta:.0f}s left)', flush=True)

    scores = {cname: score_case(cname, units, proto) for cname in ('M1', 'M2')}
    out = {
        'protocol': proto,
        'protocol_sha256': proto_hash,
        'system_props': {
            'N_dof': mem['n'],
            'mass_non_diag_ratio': float(np.linalg.norm(mem['M_phys'] - np.diag(np.diag(mem['M_phys']))) / np.linalg.norm(mem['M_phys'])),
            'k_loc': float(1.0 / float(mem['g'] @ np.linalg.solve(mem['K'], mem['g']))),
            'w_hat_10': [float(x) for x in mem['w'][:10]],
            'wp_hat_8': [float(x) for x in __import__('membrane_common').pinned_modes(mem['K'], mem['g'])[0][:8]],
            'M2_off_diag_12': mem['off_diag_12'],
            'M2_off_diag_all': mem['off_diag_all'],
            'M2_zeta_eff_8': mem['zeta_eff_M2_first8'],
        },
        'geometry': geom_all,
        'decay': decay_all,
        'scores': scores,
        'elapsed_s': time.time() - t0,
    }
    json.dump(out, open(H / 'results_stage2.json', 'w'), indent=2)
    print(f'\n=== STAGE 2 BENCHMARK COMPLETE IN {out["elapsed_s"]:.1f}s ===')
    for cname in ('M1', 'M2'):
        sc_c = scores[cname]
        print(f"\n[{cname}] FULL_hi={sc_c['full_types_hi']}")
        for u in units:
            if u == 'FULL':
                continue
            d = sc_c['units'][u]
            g = geom_all[cname][u]
            print(f"  {u:8s} tau={d['tau']:.4f} hi={d['tau_hi']:.3f} spur={d['spur']:2d}/{d['n_hp_hi']} (CH {d['spur_ch']:2d}) realAp={d['fa_matched']}/{d['n_fa']} medErr={d['med_err'] if d['med_err'] is None else round(d['med_err'],4)} res_g={g['res_g']:.3f} res_Kg={g['res_Kg']:.3f}")


if __name__ == '__main__':
    main()
