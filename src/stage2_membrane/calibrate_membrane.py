"""Calibrate 2D Q1 FE square membrane (7x7 mesh, 36 interior DOFs, M != I) at P=10:
Verify degenerate 2D frequencies, B2 dashpot off-diagonal coupling >= 0.40,
and screen 3 candidate forcing frequencies across A = 0.5..600 on FULL, M7F3, MD10, CB10, MT10.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as PT
from membrane_common import build_membrane_system, qr_cols, pinned_modes, gc

H = PT.out('stage2_membrane')


def probe_task(task):
    tag, Om, unit, A_val, j, m_args, Q = task
    mem = build_membrane_system(**m_args)
    full = mem['sys_M1']
    sysm = full if unit == 'FULL' else gc.galerkin_rom(full, Q)
    Q_eff = np.eye(mem['n']) if unit == 'FULL' else sysm.Phi
    z0 = np.zeros(2 * sysm.n)
    t0 = time.time()
    raw = gc.settle_and_classify(
        sysm, z0, float(A_val), float(Om), seed=j,
        n_set=800, n_samp=250, n_lyap=600,
        rtol=1e-9, atol=1e-11, mmax=32, per_tol=1e-6,
        lam_chaos=0.01, lam_qp=0.003,
    )
    dt = time.time() - t0
    pin_ratio = 1.0
    if raw.get('z_end') is not None:
        T = 2.0 * np.pi / float(Om)
        Y, _ = gc.integrate(sysm, raw['z_end'], 0.0, np.linspace(0, 4 * T, 129)[1:], float(A_val), float(Om), rtol=1e-9, atol=1e-11)
        X = Y[:, :mem['n']] if unit == 'FULL' else (Y[:, :sysm.n] @ Q_eff.T)
        s_rms = float(np.sqrt(np.mean((X @ mem['g']) ** 2)))
        nodal_rms = float(np.median(np.sqrt(np.mean(X ** 2, axis=0))))
        pin_ratio = s_rms / max(nodal_rms, 1e-30)
    return tag, unit, j, float(A_val), raw['type'], pin_ratio, dt


def main():
    t0 = time.time()
    # Tune cd_hat for M2 off_diag_12 >= 0.45
    best_cd = 0.35
    for cd in np.linspace(0.05, 1.5, 50):
        mt = build_membrane_system(cd_hat=float(cd))
        if mt['off_diag_12'] >= 0.45:
            best_cd = float(cd)
            break
    m_args = dict(ne=7, spring_ij=(4, 5), force_ij=(2, 3), damper_ij=(2, 5), cd_hat=best_cd, k2=0.4, k3=1.0)
    mem = build_membrane_system(**m_args)

    print('=== 2D Q1 FE SQUARE MEMBRANE VERIFICATION (7x7 mesh, N=36 DOFs, M!=I) ===')
    print('  ||M_phys - h^2 I||/||M_phys||:', round(float(np.linalg.norm(mem['M_phys'] - np.diag(np.diag(mem['M_phys']))) / np.linalg.norm(mem['M_phys'])), 4))
    print('  w_hat[:10] :', np.round(mem['w'][:10], 4))
    print('  exact[:10] :', np.round(mem['w_exact_ratio_10'], 4))
    print('  deg_g proj :', np.round(np.abs(mem['V'][:, :10].T @ mem['g']), 4))
    print('  M2 cd_hat  :', round(best_cd, 3), 'off_diag_12:', round(mem['off_diag_12'], 4), 'off_diag_all:', round(mem['off_diag_all'], 4))
    print('  M2 zeta_eff[:6]:', np.round(mem['zeta_eff_M2_first8'][:6], 4))

    K, V, g = mem['K'], mem['V'], mem['g']
    Kig = np.linalg.solve(K, g)
    Kg = K @ g
    wp, Vp = pinned_modes(K, g)
    print('  wp[:8]     :', np.round(wp[:8], 4))
    print('  k_loc = 1/(g^T K^-1 g):', round(1.0 / float(g @ Kig), 4))

    P = 12
    Kib = np.linalg.solve(K, mem['b'])
    models = {
        'FULL': None,
        'M9F3': qr_cols([V[:, :9], Kig, g, Kg], P),
        'MD12': qr_cols([V[:, :11], Kig], P),
        'M10S2': qr_cols([V[:, :10], Kig, Kib], P),
        'CB12': qr_cols([Kig, Vp[:, :11]], P),
        'MT12': V[:, :12].copy(),
    }
    res_g = {u: float(np.linalg.norm(g - Q @ (Q.T @ g))) for u, Q in models.items() if Q is not None}
    print('  res_g(P=12):', {k: round(v, 3) for k, v in res_g.items()})

    w = mem['w']
    cand_freqs = [
        ('Om_185w1', 1.85 * float(w[0])),
        ('Om_205w1', 2.05 * float(w[0])),
        ('Om_110w7', 1.10 * float(w[6])),
    ]
    A_grid = np.geomspace(5.0, 8000.0, 18)
    tasks = [(tag, om, u, Aval, j, m_args, Q)
             for tag, om in cand_freqs
             for u, Q in models.items()
             for j, Aval in enumerate(A_grid)]

    print(f'\nRunning 2D membrane strong-forcing probe ({len(tasks)} records, 8 workers)...', flush=True)
    res = {tag: {u: [None] * len(A_grid) for u in models} for tag, _ in cand_freqs}
    full_t = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for fut in as_completed([ex.submit(probe_task, tsk) for tsk in tasks]):
            tag, u, j, Aval, tp, pr, dt = fut.result()
            res[tag][u][j] = dict(A=Aval, type=tp, pin_ratio=pr, dt=dt)
            if u == 'FULL':
                full_t.append(dt)

    print(f'Membrane probe done in {time.time() - t0:.1f}s (FULL mean wall={np.mean(full_t):.2f}s)')
    for tag, om in cand_freqs:
        print(f'\n=== {tag} (Om_hat={om:.4f}) ===')
        f_hi = res[tag]['FULL'][6:]
        isP = [r['type'].startswith('P') and r['type'][1:].isdigit() for r in f_hi]
        for u in ('FULL', 'M9F3', 'MD12', 'M10S2', 'CB12', 'MT12'):
            u_hi = res[tag][u][6:]
            spur = sum(1 for ok, r in zip(isP, u_hi) if ok and r['type'] in ('CH', 'QP', 'UND'))
            min_p = min(r['pin_ratio'] for r in res[tag][u])
            print(f'  {u:5s} (fullP={sum(isP):2d}/12, spur={spur:2d}, min_pin={min_p:.3f}): ' + ' '.join(f"{r['type']:3s}" for r in res[tag][u]))

    json.dump({'m_args': m_args, 'w_hat': [float(x) for x in w], 'wp': [float(x) for x in wp], 'A_grid': [float(x) for x in A_grid], 'probe': res}, open(H / 'calibration_membrane_probe.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
