"""Step 2.1: Calibrate FE Euler-Bernoulli beam (eigenvalue check, B2 dashpot coupling,
runtime per FULL record, and 3-frequency calibration probe on FULL, MT8, and MD8).
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as PT
from beam_common import build_beam_system, qr_cols, gc

H = PT.out('stage2_membrane')


def probe_task(task):
    tag, Om, unit, A_val, j, beam_args, Q = task
    beam = build_beam_system(**beam_args)
    full = beam['sys_B1']
    sysm = full if unit == 'FULL' else gc.galerkin_rom(full, Q)
    Q_eff = np.eye(beam['n']) if unit == 'FULL' else sysm.Phi
    z0 = np.zeros(2 * sysm.n)
    t0 = time.time()
    raw = gc.settle_and_classify(
        sysm, z0, float(A_val), float(Om), seed=j,
        n_set=500, n_samp=200, n_lyap=400,
        rtol=1e-9, atol=1e-11, mmax=32, per_tol=1e-6,
        lam_chaos=0.01, lam_qp=0.003,
    )
    dt = time.time() - t0
    s_rms = 0.0
    pin_ratio = 1.0
    if 'section' in raw:
        # Check displacement level at spring using stored z_end over 2 periods
        pass
    if raw.get('z_end') is not None:
        ze = raw['z_end'] if unit == 'FULL' else (Q_eff @ raw['z_end'][:sysm.n])
        # Compute 4-period sample for s_rms vs nodal rms
        T = 2.0 * np.pi / float(Om)
        Y, _ = gc.integrate(sysm, raw['z_end'], 0.0, np.linspace(0, 4 * T, 129)[1:], float(A_val), float(Om), rtol=1e-9, atol=1e-11)
        X = Y[:, :beam['n']] if unit == 'FULL' else (Y[:, :sysm.n] @ Q_eff.T)
        s_rms = float(np.sqrt(np.mean((X @ beam['g']) ** 2)))
        nodal_w_rms = float(np.median(np.sqrt(np.mean(X[:, ::2] ** 2, axis=0))))
        pin_ratio = s_rms / max(nodal_w_rms, 1e-30)
    return tag, unit, j, float(A_val), raw['type'], s_rms, pin_ratio, dt


def main():
    t0 = time.time()
    beam_args = dict(ne=12, node_spring=8, node_force=5, node_damper=4, cd_phys=0.45, k2=0.4, k3=1.0)
    beam = build_beam_system(**beam_args)

    print('=== FE EULER-BERNOULLI BEAM VERIFICATION (ne=12, N=22 DOFs) ===')
    print('  w_phys[:4]   :', np.round(beam['w_phys'][:4], 4))
    print('  w_exact[:4]  :', np.round(beam['w_exact_4'], 4))
    print('  w_hat[:8]    :', np.round(beam['w'][:8], 4), '... w_hat[-1]=', round(float(beam['w'][-1]), 2))
    print('  modal_proj_g :', np.round(beam['modal_proj_g_first8'], 4))
    print('  B2 off-diag coupling ratio:', round(beam['off_diag_coupling_ratio_B2'], 4),
          'zeta_eff[:4]:', np.round(beam['zeta_eff_np_first6'][:4], 4))

    K, V, g = beam['K'], beam['V'], beam['g']
    Kig = np.linalg.solve(K, g)
    Q_MT8 = V[:, :8].copy()
    Q_MD8 = qr_cols([V[:, :7], Kig], 8)
    Q_M5F3 = qr_cols([V[:, :5], Kig, g, K @ g], 8)

    from beam_common import pinned_modes
    wp, _ = pinned_modes(K, g)
    Cm8 = V[:, :8].T @ beam['C_np'] @ V[:, :8]
    off_8 = np.linalg.norm(Cm8 - np.diag(np.diag(Cm8)), 'fro') / np.linalg.norm(np.diag(np.diag(Cm8)), 'fro')
    print('  wp[:6]        :', np.round(wp[:6], 4))
    print('  B2 8x8 off-diag ratio:', round(float(off_8), 4))

    w1, w2, w3 = float(beam['w'][0]), float(beam['w'][1]), float(beam['w'][2])
    cand_freqs = [
        ('Om_205w1', 2.05 * w1),
        ('Om_105w2', 1.05 * w2),
        ('Om_110w3', 1.10 * w3),
    ]
    A_grid = np.geomspace(1.0, 4000.0, 20)

    tasks = []
    for tag, om in cand_freqs:
        for unit, Q in (('FULL', None), ('MT8', Q_MT8), ('MD8', Q_MD8), ('M5F3', Q_M5F3)):
            for j, Aval in enumerate(A_grid):
                tasks.append((tag, om, unit, Aval, j, beam_args, Q))

    print(f'\nRunning calibration probe ({len(tasks)} records across 3 freqs x 4 models x 20 amps)...', flush=True)
    res = {tag: {u: [None] * len(A_grid) for u in ('FULL', 'MT8', 'MD8', 'M5F3')} for tag, _ in cand_freqs}
    full_times = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(probe_task, tsk) for tsk in tasks]
        for fut in as_completed(futs):
            tag, unit, j, Aval, tp, s_rms, pr, dt = fut.result()
            res[tag][unit][j] = dict(A=Aval, type=tp, s_rms=s_rms, pin_ratio=pr, dt=dt)
            if unit == 'FULL':
                full_times.append(dt)

    print(f'\nCalibration probe done in {time.time()-t0:.1f}s; FULL mean wall={np.mean(full_times):.2f}s (max={np.max(full_times):.2f}s)')
    for tag, om in cand_freqs:
        print(f'\n=== {tag} (Om_hat = {om:.4f}) ===')
        for u in ('FULL', 'M5F3', 'MD8', 'MT8'):
            types = [r['type'] for r in res[tag][u]]
            prs = [r['pin_ratio'] for r in res[tag][u]]
            # Count spurious ap for j >= 10
            f_hi = [res[tag]['FULL'][k] for k in range(10, len(A_grid))]
            u_hi = [res[tag][u][k] for k in range(10, len(A_grid))]
            n_fullP = sum(1 for r in f_hi if r['type'].startswith('P') and r['type'][1:].isdigit())
            spur = sum(1 for rf, ru in zip(f_hi, u_hi) if rf['type'].startswith('P') and rf['type'][1:].isdigit() and ru['type'] in ('CH', 'QP', 'UND'))
            print(f'  {u:5s}: n_fullP(j>=10)={n_fullP:2d}/10 spur={spur:2d} min_pin={min(prs):.3f} | ' + ' '.join(f'{t:2s}' for t in types))

    json.dump({'beam_args': beam_args, 'w_hat': [float(x) for x in beam['w']], 'A_grid': [float(x) for x in A_grid], 'probe': res}, open(H / 'calibration_probe.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
