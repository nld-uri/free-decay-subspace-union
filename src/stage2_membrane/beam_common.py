"""Shared FE Euler-Bernoulli beam assembly, B1 (Rayleigh) & B2 (non-proportional dashpot) models,
and 11 equal-order P=8 basis constructors in mass-orthonormalized dimensionless coordinates.
"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_k, '1')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import importlib.util
import sys
from pathlib import Path
import numpy as np
import scipy.linalg as sl

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[0]))
import paths as PT
ncvd = PT.import_ncvd()  # noqa: E402
sys.path.insert(0, str(PT.SRC / 'identification'))
import sm_basis as sm  # noqa: E402
sys.path.insert(0, str(PT.ENGINE_CODE))
sys.path.insert(0, str(PT.ENGINE_VENDOR))
import gatecore as gc  # noqa: E402
import score_numeric as sc  # noqa: E402
import analysis_numeric as AR  # noqa: E402


def assemble_clamped_beam(ne=12, L=1.0, EI=1.0, rhoA=1.0):
    """Exact Hermitian cubic FE consistent M and K for a clamped-clamped Euler-Bernoulli beam."""
    h = L / ne
    Ke = (EI / h ** 3) * np.array([
        [12.0, 6.0 * h, -12.0, 6.0 * h],
        [6.0 * h, 4.0 * h ** 2, -6.0 * h, 2.0 * h ** 2],
        [-12.0, -6.0 * h, 12.0, -6.0 * h],
        [6.0 * h, 2.0 * h ** 2, -6.0 * h, 4.0 * h ** 2],
    ])
    Me = (rhoA * h / 420.0) * np.array([
        [156.0, 22.0 * h, 54.0, -13.0 * h],
        [22.0 * h, 4.0 * h ** 2, 13.0 * h, -3.0 * h ** 2],
        [54.0, 13.0 * h, 156.0, -22.0 * h],
        [-13.0 * h, -3.0 * h ** 2, -22.0 * h, 4.0 * h ** 2],
    ])
    ndof_full = 2 * (ne + 1)
    K_full = np.zeros((ndof_full, ndof_full))
    M_full = np.zeros((ndof_full, ndof_full))
    for e in range(ne):
        i0 = 2 * e
        slc = slice(i0, i0 + 4)
        K_full[slc, slc] += Ke
        M_full[slc, slc] += Me
    # Clamped at x=0 (DOFs 0,1) and x=L (DOFs -2,-1); keep interior DOFs
    K_int = 0.5 * (K_full[2:-2, 2:-2] + K_full[2:-2, 2:-2].T)
    M_int = 0.5 * (M_full[2:-2, 2:-2] + M_full[2:-2, 2:-2].T)
    return M_int, K_int


def build_beam_system(ne=12, node_spring=8, node_force=5, node_damper=4, cd_phys=0.45, k2=0.4, k3=1.0, zeta_modal=0.01):
    """Build dimensionless mass-orthonormalized FE beam operators for Rayleigh, uniform modal, and non-proportional dashpot cases."""
    M_phys, K_phys = assemble_clamped_beam(ne=ne)
    n = M_phys.shape[0]
    beta_exact = np.array([4.730040744862704, 7.853204624095838, 10.99560783800167, 14.13716549125746])
    w_exact = beta_exact ** 2

    evals_M, evecs_M = np.linalg.eigh(M_phys)
    M_inv_sqrt = (evecs_M / np.sqrt(evals_M)) @ evecs_M.T
    M_sqrt = (evecs_M * np.sqrt(evals_M)) @ evecs_M.T

    K_raw = 0.5 * (M_inv_sqrt @ K_phys @ M_inv_sqrt + (M_inv_sqrt @ K_phys @ M_inv_sqrt).T)
    lam_raw, _ = np.linalg.eigh(K_raw)
    w_phys = np.sqrt(lam_raw)
    w1_phys = float(w_phys[0])

    K_hat = K_raw / (w1_phys ** 2)
    lam_hat, V = np.linalg.eigh(K_hat)
    w_hat = np.sqrt(lam_hat)

    idx_s = 2 * (node_spring - 1)
    idx_f = 2 * (node_force - 1)
    idx_d = 2 * (node_damper - 1)

    e_s = np.zeros(n); e_s[idx_s] = 1.0
    e_f = np.zeros(n); e_f[idx_f] = 1.0
    e_d = np.zeros(n); e_d[idx_d] = 1.0

    g_hat = (M_inv_sqrt @ e_s); g_hat /= np.linalg.norm(g_hat)
    b_hat = (M_inv_sqrt @ e_f); b_hat /= np.linalg.norm(b_hat)
    d_hat = (M_inv_sqrt @ e_d); d_hat /= np.linalg.norm(d_hat)

    # Rayleigh damping (Kelvin-Voigt): zeta_1 = zeta_3 = 0.01
    al = 0.02 * w_hat[0] * w_hat[2] / (w_hat[0] + w_hat[2])
    be = 0.02 / (w_hat[0] + w_hat[2])
    C_ray = al * np.eye(n) + be * K_hat

    # Uniform light modal damping: zeta_k = zeta_modal across all modes (no beta*K overdamping)
    C_mod = (V * (2.0 * zeta_modal * w_hat)) @ V.T
    C_mod = 0.5 * (C_mod + C_mod.T)

    # Non-proportional localized dashpot on modal baseline
    C_mod_np = C_mod + cd_phys * np.outer(d_hat, d_hat)
    Cm8 = V[:, :8].T @ C_mod_np @ V[:, :8]
    off_diag_ratio_8 = float(np.linalg.norm(Cm8 - np.diag(np.diag(Cm8)), 'fro') / np.linalg.norm(np.diag(np.diag(Cm8)), 'fro'))
    zeta_eff_mod_np = np.diag(V.T @ C_mod_np @ V) / (2.0 * w_hat)

    sys_B1 = gc.ForcedSystem(K_hat, C_ray, b_hat, elements=[(g_hat, float(k2), 2), (g_hat, float(k3), 3)], name='FE_Beam_Ray')
    sys_B1_mod = gc.ForcedSystem(K_hat, C_mod, b_hat, elements=[(g_hat, float(k2), 2), (g_hat, float(k3), 3)], name='FE_Beam_Mod')
    sys_B2_mod = gc.ForcedSystem(K_hat, C_mod_np, b_hat, elements=[(g_hat, float(k2), 2), (g_hat, float(k3), 3)], name='FE_Beam_Mod_NP')

    return {
        'n': n, 'ne': ne, 'M_phys': M_phys, 'K_phys': K_phys, 'M_sqrt': M_sqrt, 'M_inv_sqrt': M_inv_sqrt,
        'w_phys': w_phys, 'w_exact_4': w_exact, 'w1_phys': w1_phys, 'K': K_hat, 'V': V, 'w': w_hat,
        'C_ray': C_ray, 'C_mod': C_mod, 'C_np': C_mod_np, 'g': g_hat, 'b': b_hat, 'd': d_hat,
        'idx_s': idx_s, 'idx_f': idx_f, 'idx_d': idx_d,
        'al': al, 'be': be, 'cd': cd_phys,
        'off_diag_coupling_ratio_8x8': off_diag_ratio_8,
        'zeta_eff_mod_np_first8': [float(x) for x in zeta_eff_mod_np[:8]],
        'modal_proj_g_first8': [float(abs(V[:, k] @ g_hat)) for k in range(8)],
        'sys_B1': sys_B1, 'sys_B1_mod': sys_B1_mod, 'sys_B2_mod': sys_B2_mod,
    }


def qr_cols(cols, P_expected):
    Q, R = np.linalg.qr(np.column_stack(cols))
    assert Q.shape[1] == P_expected, f'Expected {P_expected} cols, got {Q.shape[1]}'
    assert np.min(np.abs(np.diag(R))) > 1e-10 * np.max(np.abs(np.diag(R))), 'Rank-deficient QR'
    return Q


def pinned_modes(K, g):
    """Compute exact (n-1) modes of K constrained by g^T x = 0."""
    u = g / np.linalg.norm(g)
    Q_full, _ = np.linalg.qr(u[:, None], mode='complete')
    Z = Q_full[:, 1:]
    Kp = 0.5 * (Z.T @ K @ Z + (Z.T @ K @ Z).T)
    wp2, Vp_sub = np.linalg.eigh(Kp)
    Vp = Z @ Vp_sub
    return np.sqrt(np.maximum(wp2, 0.0)), Vp


def build_br_bases(K, C, b, g, P=8):
    """Build first-order (BR8_fo) and second-order (BR8_so) balanced realization bases of dim P."""
    n = K.shape[0]
    Z = np.zeros((n, n))
    I = np.eye(n)
    A = np.block([[Z, I], [-K, -C]])
    B_in = np.vstack([np.zeros((n, 2)), np.column_stack([b, g])])
    C_out = np.hstack([g[None, :], np.zeros((1, n))])

    sym = lambda M: 0.5 * (M + M.T)
    def psqrt(M):
        w, V = np.linalg.eigh(sym(M))
        k = w > 1e-14 * max(w.max(), 1e-30)
        return V[:, k] * np.sqrt(w[k])

    Wc = sym(sl.solve_continuous_lyapunov(A, -B_in @ B_in.T))
    Wo = sym(sl.solve_continuous_lyapunov(A.T, -C_out.T @ C_out))
    Lc, Lo = psqrt(Wc), psqrt(Wo)
    _, hsv, Vt = np.linalg.svd(Lo.T @ Lc, full_matrices=False)
    T_bal = Lc @ Vt.T @ np.diag(1.0 / np.sqrt(hsv))
    U_disp, _, _ = np.linalg.svd(T_bal[:n, : 2 * P], full_matrices=False)
    BR_fo = U_disp[:, :P]

    Lcq, Loq = psqrt(sym(Wc[:n, :n])), psqrt(sym(Wo[:n, :n]))
    _, hsv_q, Vtq = np.linalg.svd(Loq.T @ Lcq, full_matrices=False)
    Tq = Lcq @ Vtq.T @ np.diag(1.0 / np.sqrt(hsv_q))
    BR_so, _ = np.linalg.qr(Tq[:, :P])
    return BR_fo, BR_so


def build_free_decay_bases(sys_full, beam, energy_scale=12.0, P=8, n_windows=12):
    """Simulate one clean free decay released in modes 1-4 and build U8 (NCVD union) + POD8."""
    V, w, n = beam['V'], beam['w'], beam['n']
    # Distribute initial kinetic energy equally across modes 1-4 (high amplitude so spring strongly stiffens)
    masters = [0, 1, 2, 3]
    v_mode = np.sqrt(2.0 * energy_scale / len(masters))
    v0 = np.sum([v_mode * V[:, m] for m in masters], axis=0)
    z0 = np.r_[np.zeros(n), v0]

    # Sample at ~12x Nyquist of mode 8 (or mode 10) for NCVD over ~60 fundamental periods
    w_sample_ref = float(w[9])
    dt = min(0.15, (2.0 * np.pi / w_sample_ref) / 8.0)
    T_tot = 120.0 * (2.0 * np.pi / float(w[0]))
    t = np.arange(0.0, T_tot, dt)
    Y, info = gc.integrate(sys_full, z0, 0.0, t, 0.0, 1.0, rtol=1e-9, atol=1e-11)
    assert info['status'] == 0, f'Beam free decay failed: {info}'
    disp, vel = Y[:, :n], Y[:, n:]
    s = disp @ beam['g']
    fnl = np.outer(0.4 * s ** 2 + 1.0 * s ** 3, beam['g'])
    acc = -(disp @ beam['K'].T + vel @ sys_full.C.T + fnl)

    order = sm.reference_order(w, masters)
    idn = sm.identify(disp, vel, acc, V[:, order], list(range(len(masters))), n_windows=n_windows)
    F = []
    fam_ranks = []
    for m in range(len(masters)):
        M = idn['masters'][m]
        U, sv, r = sm.robustness_svd(M['S3'])
        F.append(U[:, :r])
        fam_ranks.append(int(r))
    Ua, s_union, _ = np.linalg.svd(np.hstack(F), full_matrices=False)
    U8 = Ua[:, :P]
    # POD8 from exact same displacement snapshots
    Up, _, _ = np.linalg.svd(disp.T, full_matrices=False)
    POD8 = Up[:, :P]
    # Verify spring rms contraction in first vs last window
    e0, e1 = sm.equal_edges(len(t), n_windows)[0], sm.equal_edges(len(t), n_windows)[-1]
    rms_first = np.sqrt(np.mean(disp[e0[0]:e0[1]] ** 2, axis=0))
    rms_last = np.sqrt(np.mean(disp[e1[0]:e1[1]] ** 2, axis=0))
    spring_pin_ratio_first = float((np.std(disp[e0[0]:e0[1]] @ beam['g'])) / np.median(rms_first))
    spring_pin_ratio_last = float((np.std(disp[e1[0]:e1[1]] @ beam['g'])) / np.median(rms_last))
    return U8, POD8, {
        'dt': float(dt),
        'n_samples': len(t),
        'fam_ranks': fam_ranks,
        'union_rank_1e6': int((s_union > 1e-6).sum()),
        'sigma_union': [float(f'{x:.4e}') for x in s_union[:12]],
        'spring_rms_ratio_first': spring_pin_ratio_first,
        'spring_rms_ratio_last': spring_pin_ratio_last,
    }


def build_all_P8_bases(beam, decay_sys, energy_scale=12.0, P=8):
    """Build all 11 equal-order P=8 bases for the FE beam system."""
    K, V, g, b = beam['K'], beam['V'], beam['g'], beam['b']
    Kig = np.linalg.solve(K, g)
    Kib = np.linalg.solve(K, b)
    Kg = K @ g
    wp, Vp = pinned_modes(K, g)

    U8, POD8, decay_diag = build_free_decay_bases(decay_sys, beam, energy_scale=energy_scale, P=P)
    BR8_fo, BR8_so = build_br_bases(K, decay_sys.C, b, g, P=P)

    bases = {
        'M5F3': qr_cols([V[:, :5], Kig, g, Kg], P),
        'M6F2': qr_cols([V[:, :6], Kig, g], P),
        'FP8': qr_cols([V[:, :4], Vp[:, :4]], P),
        'U8': U8,
        'BR8_so': BR8_so,
        'BR8_fo': BR8_fo,
        'MD8': qr_cols([V[:, :7], Kig], P),
        'M6S2': qr_cols([V[:, :6], Kig, Kib], P),
        'CB8': qr_cols([Kig, Vp[:, :7]], P),
        'POD8': POD8,
        'MT8': V[:, :P].copy(),
    }
    res = lambda Q, v: float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))
    geom = {}
    for name, Q in bases.items():
        geom[name] = {
            'lev_g': float(np.linalg.norm(Q.T @ g) ** 2),
            'res_Kinv_g': res(Q, Kig),
            'res_g': res(Q, g),
            'res_Kg': res(Q, Kg),
        }
    return bases, geom, decay_diag
