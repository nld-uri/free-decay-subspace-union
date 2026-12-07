"""Step 2.1b: Probe modal-damped FE Euler-Bernoulli beam (zeta=0.01 uniform)
at P=5 and P=6 across 4 frequencies and A = 5..20000.
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as PT
from beam_common import build_beam_system, qr_cols, pinned_modes, gc

H = PT.out('stage2_membrane')


def probe_task(task):
    tag, Om, unit, A_val, j, beam_args, Q = task
    beam = build_beam_system(**beam_args)
    full = beam['sys_B1_mod']
    sysm = full if unit == 'FULL' else gc.galerkin_rom(full, Q)
    z0 = np.zeros(2 * sysm.n)
    t0 = time.time()
    raw = gc.settle_and_classify(
        sysm, z0, float(A_val), float(Om), seed=j,
        n_set=500, n_samp=200, n_lyap=400,
        rtol=1e-9, atol=1e-11, mmax=32, per_tol=1e-6,
        lam_chaos=0.01, lam_qp=0.003,
    )
    return tag, unit, j, float(A_val), raw['type'], time.time() - t0


def main():
    t0 = time.time()
    # Calibrate cd_phys on modal beam so 8x8 off-diagonal coupling >= 0.40 while zeta_eff_1 ~ 0.025
    b_tmp = build_beam_system(cd_phys=0.10)
    # Find cd_phys giving off_diag_coupling_ratio_8x8 ~ 0.45
    best_cd = 0.10
    for cd in np.linspace(0.10, 2.0, 40):
        bt = build_beam_system(cd_phys=float(cd))
        if bt['off_diag_coupling_ratio_8x8'] >= 0.42:
            best_cd = float(cd)
            break
    beam_args = dict(ne=12, node_spring=8, node_force=5, node_damper=4, cd_phys=best_cd, k2=0.4, k3=1.0, zeta_modal=0.01)
    beam = build_beam_system(**beam_args)
    print(f"Modal beam calibrated: cd={best_cd:.3f}, 8x8 off-diag coupling={beam['off_diag_coupling_ratio_8x8']:.3f}, zeta_eff[:6]={np.round(beam['zeta_eff_mod_np_first8'][:6], 4)}")

    K, V, g = beam['K'], beam['V'], beam['g']
    Kig = np.linalg.solve(K, g)
    Kg = K @ g
    _, Vp = pinned_modes(K, g)

    models = {'FULL': None}
    for P in (5, 6):
        models[f'MT{P}'] = V[:, :P].copy()
        models[f'MD{P}'] = qr_cols([V[:, :P - 1], Kig], P)
        models[f'CB{P}'] = qr_cols([Kig, Vp[:, :P - 1]], P)
        models[f'M{P - 3}F3'] = qr_cols([V[:, :P - 3], Kig, g, Kg], P)

    w = beam['w']
    cand_freqs = [
        ('Om_105w2', 1.05 * float(w[1])),
        ('Om_135w2', 1.35 * float(w[1])),
        ('Om_110w3', 1.10 * float(w[2])),
        ('Om_105w4', 1.05 * float(w[3])),
    ]
    A_grid = np.geomspace(5.0, 20000.0, 16)
    tasks = [(tag, om, u, Aval, j, beam_args, Q)
             for tag, om in cand_freqs
             for u, Q in models.items()
             for j, Aval in enumerate(A_grid)]

    print(f'Running modal beam probe ({len(tasks)} records across 4 freqs, P=5 & P=6, 8 workers)...', flush=True)
    res = {tag: {u: [None] * len(A_grid) for u in models} for tag, _ in cand_freqs}
    full_t = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for fut in as_completed([ex.submit(probe_task, tsk) for tsk in tasks]):
            tag, u, j, Aval, tp, dt = fut.result()
            res[tag][u][j] = dict(A=Aval, type=tp, dt=dt)
            if u == 'FULL':
                full_t.append(dt)

    print(f'Modal probe done in {time.time() - t0:.1f}s (FULL mean wall={np.mean(full_t):.2f}s)')
    for tag, om in cand_freqs:
        print(f'\n=== {tag} (Om_hat={om:.4f}) ===')
        f_hi = res[tag]['FULL'][4:]
        is_P_full = [r['type'].startswith('P') and r['type'][1:].isdigit() for r in f_hi]
        print(f'  FULL (j>=4 P={sum(is_P_full)}/12): ' + ' '.join(f"{r['type']:3s}" for r in res[tag]['FULL']))
        for P in (5, 6):
            for fam in (f'M{P-3}F3', f'MD{P}', f'CB{P}', f'MT{P}'):
                u_hi = res[tag][fam][4:]
                spur = sum(1 for p_ok, r in zip(is_P_full, u_hi) if p_ok and r['type'] in ('CH', 'QP', 'UND'))
                print(f'  {fam:5s} spur={spur:2d}/{sum(is_P_full)}: ' + ' '.join(f"{r['type']:3s}" for r in res[tag][fam]))

    json.dump({'beam_args': beam_args, 'A_grid': [float(x) for x in A_grid], 'probe': res}, open(H / 'calibration_modal_probe.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
