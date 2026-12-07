"""2D Bilinear Q1 FE Square Membrane (7x7 mesh, 6x6=36 interior DOFs, consistent mass M != I)
with off-center grounded quadratic-cubic spring at (4,5), forcing at (2,3),
and localized non-proportional dashpot at (2,5) (Case M2) alongside modal/Rayleigh Case M1.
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


def assemble_q1_membrane(ne=7, L=1.0):
    """Assemble exact 2D Q1 bilinear FE consistent M and K on [0, L]^2 with Dirichlet boundary u=0."""
    h = L / ne
    Ke = (1.0 / 6.0) * np.array([
        [4.0, -1.0, -2.0, -1.0],
        [-1.0, 4.0, -1.0, -2.0],
        [-2.0, -1.0, 4.0, -1.0],
        [-1.0, -2.0, -1.0, 4.0],
    ])
    Me = (h ** 2 / 36.0) * np.array([
        [4.0, 2.0, 1.0, 2.0],
        [2.0, 4.0, 2.0, 1.0],
        [1.0, 2.0, 4.0, 2.0],
        [2.0, 1.0, 2.0, 4.0],
    ])
    nn = ne + 1
    ntot = nn * nn
    K_all = np.zeros((ntot, ntot))
    M_all = np.zeros((ntot, ntot))
    gid = lambda i, j: i * nn + j
    for ex in range(ne):
        for ey in range(ne):
            nodes = [gid(ex, ey), gid(ex + 1, ey), gid(ex + 1, ey + 1), gid(ex, ey + 1)]
            idx = np.ix_(nodes, nodes)
            K_all[idx] += Ke
            M_all[idx] += Me
    interior = [gid(i, j) for i in range(1, ne) for j in range(1, ne)]
    idx_int = np.ix_(interior, interior)
    K_int = 0.5 * (K_all[idx_int] + K_all[idx_int].T)
    M_int = 0.5 * (M_all[idx_int] + M_all[idx_int].T)
    return M_int, K_int


def build_membrane_system(ne=7, spring_ij=(4, 5), force_ij=(2, 3), damper_ij=(2, 5), cd_hat=0.35, k2=0.4, k3=1.0):
    """Build dimensionless mass-orthonormalized 2D FE membrane for M1 (Rayleigh) and M2 (non-proportional)."""
    M_phys, K_phys = assemble_q1_membrane(ne=ne)
    n_int = ne - 1
    n = M_phys.shape[0]
    node_idx = lambda i, j: (i - 1) * n_int + (j - 1)

    evals_M, evecs_M = np.linalg.eigh(M_phys)
    M_inv_sqrt = (evecs_M / np.sqrt(evals_M)) @ evecs_M.T
    M_sqrt = (evecs_M * np.sqrt(evals_M)) @ evecs_M.T

    K_raw = 0.5 * (M_inv_sqrt @ K_phys @ M_inv_sqrt + (M_inv_sqrt @ K_phys @ M_inv_sqrt).T)
    lam_raw, _ = np.linalg.eigh(K_raw)
    w_phys = np.sqrt(lam_raw)
    w1_phys = float(w_phys[0])

    # Dimensionless time t_tilde = w1_phys * t -> K_hat = K_raw / w1_phys^2, w_hat[0] = 1.0
    K_hat = K_raw / (w1_phys ** 2)
    lam_hat, V = np.linalg.eigh(K_hat)
    w_hat = np.sqrt(lam_hat)

    is_idx = node_idx(*spring_ij)
    if_idx = node_idx(*force_ij)
    id_idx = node_idx(*damper_ij)

    es = np.zeros(n); es[is_idx] = 1.0
    ef = np.zeros(n); ef[if_idx] = 1.0
    ed = np.zeros(n); ed[id_idx] = 1.0

    # Mass-orthonormalized unit directions
    g_hat = M_inv_sqrt @ es; g_hat /= np.linalg.norm(g_hat)
    b_hat = M_inv_sqrt @ ef; b_hat /= np.linalg.norm(b_hat)
    d_hat = M_inv_sqrt @ ed; d_hat /= np.linalg.norm(d_hat)

    # M1: Rayleigh damping zeta_1 = zeta_3 = 0.01 (matching chain & Section 2 convention)
    al = 0.02 * w_hat[0] * w_hat[2] / (w_hat[0] + w_hat[2])
    be = 0.02 / (w_hat[0] + w_hat[2])
    C_ray = al * np.eye(n) + be * K_hat

    # M2: Non-proportional discrete dashpot added to Rayleigh baseline
    C_np = C_ray + cd_hat * np.outer(d_hat, d_hat)
    Cm12 = V[:, :12].T @ C_np @ V[:, :12]
    off_diag_12 = float(np.linalg.norm(Cm12 - np.diag(np.diag(Cm12)), 'fro') / np.linalg.norm(np.diag(np.diag(Cm12)), 'fro'))
    Cm_all = V.T @ C_np @ V
    off_diag_all = float(np.linalg.norm(Cm_all - np.diag(np.diag(Cm_all)), 'fro') / np.linalg.norm(np.diag(np.diag(Cm_all)), 'fro'))
    zeta_eff = np.diag(Cm_all) / (2.0 * w_hat)

    sys_M1 = gc.ForcedSystem(K_hat, C_ray, b_hat, elements=[(g_hat, float(k2), 2), (g_hat, float(k3), 3)], name='FE_Membrane_M1')
    sys_M2 = gc.ForcedSystem(K_hat, C_np, b_hat, elements=[(g_hat, float(k2), 2), (g_hat, float(k3), 3)], name='FE_Membrane_M2')

    # Exact continuum frequencies for [0,1]^2 normalized by sqrt(2)*pi
    exact_pairs = sorted([(m * m + n_m * n_m, m, n_m) for m in range(1, 7) for n_m in range(1, 7)])
    w_exact_norm = np.array([np.sqrt(p[0] / 2.0) for p in exact_pairs[:10]])

    return {
        'n': n, 'ne': ne, 'M_phys': M_phys, 'K_phys': K_phys, 'M_sqrt': M_sqrt, 'M_inv_sqrt': M_inv_sqrt,
        'w_phys': w_phys, 'w1_phys': w1_phys, 'w_exact_ratio_10': w_exact_norm,
        'K': K_hat, 'V': V, 'w': w_hat, 'C_ray': C_ray, 'C_np': C_np,
        'g': g_hat, 'b': b_hat, 'd': d_hat,
        'al': al, 'be': be, 'cd_hat': cd_hat,
        'off_diag_12': off_diag_12, 'off_diag_all': off_diag_all,
        'zeta_eff_M2_first8': [float(x) for x in zeta_eff[:8]],
        'sys_M1': sys_M1, 'sys_M2': sys_M2,
    }


def qr_cols(cols, P_expected):
    Q, R = np.linalg.qr(np.column_stack(cols))
    assert Q.shape[1] == P_expected, f'Expected {P_expected}, got {Q.shape[1]}'
    assert np.min(np.abs(np.diag(R))) > 1e-10 * np.max(np.abs(np.diag(R)))
    return Q


def pinned_modes(K, g):
    u = g / np.linalg.norm(g)
    Q_full, _ = np.linalg.qr(u[:, None], mode='complete')
    Z = Q_full[:, 1:]
    Kp = 0.5 * (Z.T @ K @ Z + (Z.T @ K @ Z).T)
    wp2, Vp_sub = np.linalg.eigh(Kp)
    return np.sqrt(np.maximum(wp2, 0.0)), Z @ Vp_sub


def build_br_bases(K, C, b, g, P=10):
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


def _active_degenerate_modes(w, V, g, tol=1e-6):
    """Rotate each degenerate eigenspace so one basis vector maximizes |v^T g| and its partner is nodal to g."""
    V_rot = V.copy()
    i = 0
    n = len(w)
    while i < n:
        j = i + 1
        while j < n and abs(w[j] - w[i]) < tol * max(1.0, w[i]):
            j += 1
        if j - i > 1:
            B = V_rot[:, i:j]
            proj = B @ (B.T @ g)
            nrm = np.linalg.norm(proj)
            if nrm > 1e-12:
                q0 = proj / nrm
                Q_sub, _ = np.linalg.qr(np.column_stack([q0, B]), mode='complete')
                V_rot[:, i:j] = Q_sub[:, : (j - i)]
        i = j
    return V_rot


def build_free_decay_bases(sys_full, mem, energy_scale=4000.0, P=12, n_windows=12):
    w, n = mem['w'], mem['n']
    V = mem['V']  # Unrotated FE eigenmodes (no g-alignment hiding degenerate twins)
    masters = list(range(8))
    e_per_mode = 2000.0
    dt = min(0.14, (2.0 * np.pi / float(w[-1])) / 4.0)
    T_tot = 100.0 * (2.0 * np.pi / float(w[0]))
    t = np.arange(0.0, T_tot, dt)

    F, fam_ranks, X_pod = [], [], []
    pin_first_list, pin_last_list = [], []
    for m in masters:
        v0 = np.sqrt(2.0 * e_per_mode) * V[:, m]
        z0 = np.r_[np.zeros(n), v0]
        Y, info = gc.integrate(sys_full, z0, 0.0, t, 0.0, 1.0, rtol=1e-9, atol=1e-11)
        assert info['status'] == 0
        disp, vel = Y[:, :n], Y[:, n:]
        X_pod.append(disp)
        s = disp @ mem['g']
        fnl = np.outer(0.4 * s ** 2 + 1.0 * s ** 3, mem['g'])
        acc = -(disp @ mem['K'].T + vel @ sys_full.C.T + fnl)

        edges = sm.equal_edges(disp.shape[0], n_windows)
        rank, _ = sm.min_numerical_rank(disp, vel, edges)
        decomp = sm.toolbox_decomposition(rank)
        wins = sm.decompose_windows(disp, vel, acc, edges, decomp)
        order = sm.reference_order(w, [m])
        L = V[:, order] / np.linalg.norm(V[:, order], axis=0)
        tr = sm.track(wins, L)

        S3, _ = sm.sm3_shapes(tr, 0)
        U3, _, r3 = sm.robustness_svd(S3)
        F.append(U3[:, :r3])
        fam_ranks.append(int(r3))
        e0, e1 = edges[0], edges[-1]
        pin_first_list.append(float(np.std(disp[e0[0]:e0[1]] @ mem['g']) / np.median(np.std(disp[e0[0]:e0[1]], axis=0))))
        pin_last_list.append(float(np.std(disp[e1[0]:e1[1]] @ mem['g']) / np.median(np.std(disp[e1[0]:e1[1]], axis=0))))

    Ua, s_union, _ = np.linalg.svd(np.hstack(F), full_matrices=False)
    U_p = Ua[:, :P].copy()
    if U_p.shape[1] < P:
        for k in range(n):
            if U_p.shape[1] >= P:
                break
            v = V[:, k] - U_p @ (U_p.T @ V[:, k])
            if np.linalg.norm(v) > 1e-8:
                U_p = np.column_stack([U_p, v / np.linalg.norm(v)])
    Up, _, _ = np.linalg.svd(np.vstack(X_pod).T, full_matrices=False)
    POD_p = Up[:, :P]

    return U_p, POD_p, {
        'protocol': 'per_mode_unrotated_8',
        'e_per_mode': e_per_mode,
        'masters': masters,
        'fam_ranks': fam_ranks,
        'rank_1e6': int((s_union > 1e-6).sum()),
        'sigma_union': [float(f'{x:.4e}') for x in s_union[:14]],
        'pin_first': float(np.mean(pin_first_list)),
        'pin_last': float(np.mean(pin_last_list)),
    }


def build_all_P_bases(mem, decay_sys, energy_scale=80.0, P=10):
    K, V, g, b = mem['K'], mem['V'], mem['g'], mem['b']
    Kig = np.linalg.solve(K, g)
    Kib = np.linalg.solve(K, b)
    Kg = K @ g
    wp, Vp = pinned_modes(K, g)

    U_p, POD_p, decay_diag = build_free_decay_bases(decay_sys, mem, energy_scale=energy_scale, P=P)
    BR_fo, BR_so = build_br_bases(K, decay_sys.C, b, g, P=P)

    # Note: for degenerate modes orthogonal to g, Vp has identical modes to V, so QR handles linear dependence cleanly!
    # Pick independent free+pinned columns cleanly using SVD/QR selector:
    fp_pool = []
    # Interleave free & pinned linearly independent vectors up to P
    Q_fp = np.empty((mem['n'], 0))
    for k in range(P):
        for cand in (V[:, k], Vp[:, k]):
            if Q_fp.shape[1] >= P:
                break
            u = cand - Q_fp @ (Q_fp.T @ cand) if Q_fp.shape[1] else cand.copy()
            if np.linalg.norm(u) > 1e-8:
                Q_fp = np.column_stack([Q_fp, u / np.linalg.norm(u)])
        if Q_fp.shape[1] >= P:
            break

    # Craig-Bampton: constraint mode Kig + first P-1 pinned modes
    CB_p = qr_cols([Kig, Vp[:, :P - 1]], P)

    bases = {
        f'M{P - 3}F3': qr_cols([V[:, :P - 3], Kig, g, Kg], P),
        f'M{P - 2}F2': qr_cols([V[:, :P - 2], Kig, g], P),
        f'FP{P}': Q_fp,
        f'U{P}': U_p,
        f'BR{P}_so': BR_so,
        f'BR{P}_fo': BR_fo,
        f'MD{P}': qr_cols([V[:, :P - 1], Kig], P),
        f'M{P - 2}S2': qr_cols([V[:, :P - 2], Kig, Kib], P),
        f'CB{P}': CB_p,
        f'POD{P}': POD_p,
        f'MT{P}': V[:, :P].copy(),
    }
    res = lambda Q, v: float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))
    geom = {
        name: {
            'lev_g': float(np.linalg.norm(Q.T @ g) ** 2),
            'res_Kinv_g': res(Q, Kig),
            'res_g': res(Q, g),
            'res_Kg': res(Q, Kg),
        }
        for name, Q in bases.items()
    }
    return bases, geom, decay_diag
