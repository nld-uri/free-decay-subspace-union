"""Stage 1, Experiment 1B: U12a noise-floor and blind-release stress tests.
Tests additive Gaussian measurement noise (100, 80, 70, 60, 50 dB) on the accepted
free decay rin_S5.npz and two blind unforced releases (uniform modes 1-6 and velocity
impulse at mass 21), measuring union singular values, resolvent residuals, and
rest-start census performance (49 scored records at 2.05 w1).
"""
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import importlib.util
import json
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
ncvd = PT.import_ncvd()  # noqa: E402
sys.path.insert(0, str(PT.SRC / 'identification'))
import sm_basis as sm  # noqa: E402
sys.path.insert(0, str(PT.ENGINE_CODE))
sys.path.insert(0, str(PT.ENGINE_VENDOR))
import engine as E  # noqa: E402
import analyze_results as AR  # noqa: E402
import score_numeric as sc  # noqa: E402

gc = E.gc


def build_chain_ops():
    N = 40
    K = np.diag(np.full(N, 2.0176)) - np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1)
    w = np.sqrt(np.linalg.eigvalsh(K))
    al = 0.02 * w[0] * w[2] / (w[0] + w[2])
    be = 0.02 / (w[0] + w[2])
    C = al * np.eye(N) + be * K
    g = np.eye(N)[:, 28]
    Kig = np.linalg.solve(K, g)
    Kg = K @ g
    return K, C, g, Kig, Kg


def identify_union(disp, vel, acc, V, omega, masters, nw=16):
    order = sm.reference_order(omega, masters)
    idn = sm.identify(disp, vel, acc, V[:, order], list(range(len(masters))), n_windows=nw)
    F = []
    fam_ranks = []
    for m in range(len(masters)):
        M = idn['masters'][m]
        U, sv, r = sm.robustness_svd(M['S3'])
        F.append(U[:, :r])
        fam_ranks.append(int(r))
    Ua, s, _ = np.linalg.svd(np.hstack(F), full_matrices=False)
    rank_1e6 = int((s > 1e-6).sum())
    rank_1e8 = int((s > 1e-8).sum())
    Q12 = Ua[:, :12] if Ua.shape[1] >= 12 else Ua
    return Q12, s, fam_ranks, rank_1e6, rank_1e8, int(idn['rank'])


def metrics_for_basis(Q, U12_clean, K, g, Kig, Kg):
    res = lambda v: float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))
    lev29 = float(np.sum(Q[28, :] ** 2))
    ang = np.degrees(sl.subspace_angles(Q, U12_clean))
    return {
        'P': int(Q.shape[1]),
        'lev29': lev29,
        'res_Kinv_g': res(Kig),
        'res_g': res(g),
        'res_Kg': res(Kg),
        'max_angle_to_U12a_deg': float(np.max(ang)),
    }


def rest_census_task(task):
    tag, j, base_file = task
    Q = np.load(base_file)[tag]
    E.OM = float(E.PLAN['Om'])
    full, _ = E.model('FULL')
    rom = gc.galerkin_rom(full, Q)
    Q = rom.Phi
    z0 = np.zeros(2 * Q.shape[1])
    r, _ = E.census_record(rom, Q, 'rest', j, z0)
    return tag, j, r


def score_rest_records(tag_records):
    full, _ = E.model('FULL')
    cenF = AR.census('FULL')
    ref = AR.reference(cenF, [])
    rest_full = [r for r in cenF['records'] if r['ic'] == 'rest']
    out = {}
    for tag, by_j in tag_records.items():
        rows = []
        for rf in rest_full:
            rr = by_j[rf['j']]
            s, why = sc.record_score('S5', ref, rf, rr)
            rows.append(dict(j=rf['j'], A=rf['A'], full=rf['type'], red=rr['type'], score=s))
        sc_rows = [r for r in rows if r['score'] is not None]
        hp = [r for r in sc_rows if r['A'] >= 50 and r['full'].startswith('P') and r['full'][1:].isdigit()]
        fa = [r for r in sc_rows if r['full'] in ('CH', 'QP')]
        out[tag] = {
            'tau_rest': float(np.mean([r['score'] for r in sc_rows])),
            'n_scored': len(sc_rows),
            'full_matches': sum(r['score'] == 1 for r in sc_rows),
            'tau_A50': float(np.mean([r['score'] for r in sc_rows if r['A'] >= 50])),
            'n_hp_A50': len(hp),
            'spur_ap': sum(r['red'] in ('CH', 'QP', 'UND') for r in hp),
            'spur_ch': sum(r['red'] == 'CH' for r in hp),
            'fa_matched': sum(r['score'] == 1 for r in fa),
            'n_fa': len(fa),
        }
    return out


def make_blind_decay(full, K, C, g, t, v0):
    z0 = np.r_[np.zeros(40), v0]
    Y, info = gc.integrate(full, z0, 0.0, t, 0.0, float(E.PLAN['Om']), rtol=1e-10, atol=1e-12)
    assert info['status'] == 0, f'Free decay integration failed: {info}'
    disp = Y[:, :40]
    vel = Y[:, 40:]
    s = disp @ g
    fnl = np.outer(0.4 * s ** 2 + s ** 3, g)
    acc = -(disp @ K.T + vel @ C.T + fnl)
    return disp, vel, acc


def main():
    t0 = time.time()
    D = np.load(PT.FREEDECAY / 'rin_S5.npz')
    t = D['t']
    disp0, vel0, acc0 = D['disp'], D['vel'], D['acc']
    V, omega = D['V'], D['omega']
    U12_ref = np.load(PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz')['U12a']
    K, C, g, Kig, Kg = build_chain_ops()

    # 0. Exact clean reproduction check
    Q_clean, s_clean, fam_clean, r6_c, r8_c, idr_c = identify_union(disp0, vel0, acc0, V, omega, [0, 2, 3, 4])
    ang_clean = float(np.max(np.degrees(sl.subspace_angles(Q_clean, U12_ref))))
    print(f'Clean U12a reproduction max angle = {ang_clean:.3e} deg; rank@1e-6={r6_c}')
    assert ang_clean < 1e-6, f'Clean U12a mismatch: {ang_clean}'

    # 1. Noise sweep across SNRs & seeds
    rms_d = float(np.sqrt(np.mean(disp0 ** 2)))
    rms_v = float(np.sqrt(np.mean(vel0 ** 2)))
    rms_a = float(np.sqrt(np.mean(acc0 ** 2)))

    bases_for_census = {'clean': Q_clean}
    noise_summary = {}
    snrs = (140, 120, 110, 100, 80, 60)
    for snr in snrs:
        scale = 10.0 ** (-snr / 20.0)
        seed_rows = []
        for seed in range(3):
            rng = np.random.default_rng(20261206 + 100 * snr + seed)
            dn = disp0 + (scale * rms_d) * rng.standard_normal(disp0.shape)
            vn = vel0 + (scale * rms_v) * rng.standard_normal(vel0.shape)
            an = acc0 + (scale * rms_a) * rng.standard_normal(acc0.shape)
            Q_n, s_n, fam_n, r6, r8, idr = identify_union(dn, vn, an, V, omega, [0, 2, 3, 4])
            m = metrics_for_basis(Q_n, U12_ref, K, g, Kig, Kg)
            m.update(
                seed=seed,
                rank_1e6=r6,
                rank_1e8=r8,
                state_rank=idr,
                fam_ranks=fam_n,
                sigma_8_to_14=[float(f'{x:.4e}') for x in s_n[7:14]],
            )
            seed_rows.append(m)
            if seed == 0 and snr in (140, 120, 100, 80):
                bases_for_census[f'snr_{snr}'] = Q_n
        noise_summary[f'{snr}dB'] = {
            'snr_dB': snr,
            'rel_noise': scale,
            'median_rank_1e6': float(np.median([x['rank_1e6'] for x in seed_rows])),
            'median_lev29': float(np.median([x['lev29'] for x in seed_rows])),
            'median_res_g': float(np.median([x['res_g'] for x in seed_rows])),
            'median_res_Kg': float(np.median([x['res_Kg'] for x in seed_rows])),
            'median_angle_U12a_deg': float(np.median([x['max_angle_to_U12a_deg'] for x in seed_rows])),
            'trials': seed_rows,
        }
        print(
            f"SNR={snr:3d}dB: rank@1e-6={noise_summary[f'{snr}dB']['median_rank_1e6']:.1f}, "
            f"lev29={noise_summary[f'{snr}dB']['median_lev29']:.3f}, "
            f"res_g={noise_summary[f'{snr}dB']['median_res_g']:.3f}, "
            f"max_ang={noise_summary[f'{snr}dB']['median_angle_U12a_deg']:.2f} deg"
        )

    # 2. Blind (non-census-informed) releases matching kinetic energy of rin_S5
    full, _ = E.model('FULL')
    E0 = 0.5 * float(np.sum(vel0[0] ** 2))
    v_low6 = np.sqrt(2.0 * E0 / 6.0) * np.sum(V[:, :6], axis=1)
    v_imp21 = np.sqrt(2.0 * E0) * np.eye(40)[:, 20]

    blind_specs = [
        ('blind_low6', v_low6, [0, 1, 2, 3]),
        ('blind_imp21', v_imp21, [0, 1, 2, 3]),
    ]
    blind_geom = {}
    for btag, v0, masters in blind_specs:
        d_b, v_b, a_b = make_blind_decay(full, K, C, g, t, v0)
        Qb, sb, famb, r6b, r8b, idrb = identify_union(d_b, v_b, a_b, V, omega, masters)
        bm = metrics_for_basis(Qb, U12_ref, K, g, Kig, Kg)
        bm.update(
            masters=masters,
            rank_1e6=r6b,
            fam_ranks=famb,
            state_rank=idrb,
            sigma_8_to_14=[float(f'{x:.4e}') for x in sb[7:14]],
        )
        blind_geom[btag] = bm
        bases_for_census[btag] = Qb
        print(f"{btag:12s}: rank@1e-6={r6b}, lev29={bm['lev29']:.3f}, res_g={bm['res_g']:.3f}, res_Kg={bm['res_Kg']:.3f}, max_ang={bm['max_angle_to_U12a_deg']:.2f} deg")

    base_file = str(H / 'bases_1b.npz')
    np.savez(base_file, **bases_for_census)

    # 3. Rest-start census (51 amplitudes -> 49 scored) for clean + noisy seed0 + blind bases
    n = len(E.GRID)
    jobs = [(tag, j, base_file) for tag in bases_for_census for j in range(n)]
    print(f'Running rest census for {len(bases_for_census)} bases ({len(jobs)} records)...', flush=True)
    by_tag = {tag: {} for tag in bases_for_census}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for tag, j, r in ex.map(rest_census_task, jobs, chunksize=4):
            by_tag[tag][j] = r

    census_scores = score_rest_records(by_tag)
    out = {
        'clean_check': {'max_angle_deg': ang_clean, 'rank_1e6': r6_c, 'sigma_8_to_14': [float(f'{x:.4e}') for x in s_clean[7:14]]},
        'noise_geometry': noise_summary,
        'blind_geometry': blind_geom,
        'rest_census_scores': census_scores,
        'elapsed_s': time.time() - t0,
    }
    json.dump(out, open(H / 'results_1b_noise_blind.json', 'w'), indent=2)
    print(f'\n=== 1B REST CENSUS COMPLETE IN {out["elapsed_s"]:.1f}s ===')
    for tag in ['clean', 'snr_140', 'snr_120', 'snr_100', 'snr_80', 'blind_low6', 'blind_imp21']:
        c = census_scores[tag]
        print(f"  {tag:12s}: tau={c['tau_rest']:.4f} hi={c['tau_A50']:.3f} spur={c['spur_ap']:2d}/{c['n_hp_A50']} realAp={c['fa_matched']}/{c['n_fa']}")


if __name__ == '__main__':
    main()
