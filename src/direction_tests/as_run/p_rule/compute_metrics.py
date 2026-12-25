"""Track 6: compute every a priori basis-size metric of predeclaration.md (Sect. 3-4) for every family and size,
on the membrane (cases M1, M2; Omega = 1.85 w1 and the held-out 1.10 w7) and the chain (Omega = 2.05 w1).
No nonlinear reduced forced model is run here. Writes metrics_all.csv, admissibility.csv, spectra.npz, basis_checks.csv.
Usage: python compute_metrics.py <eng_paper_dir> <out_dir>"""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, csv
from pathlib import Path
import numpy as np
import scipy.linalg as sl

PAPER = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(exist_ok=True)
S2 = PAPER / 's2'
sys.path.insert(0, str(S2))
sys.dont_write_bytecode = True
import membrane_common as mc  # noqa: E402
gc = mc.gc
TREE = Path(__import__('os').environ['STUDY_WORKSPACE'])


# ---- copied unchanged from br12_frf/frf_check.py ----
def frf_cols(K, C, w, B):
    """Displacement response X(w) = (K - w^2 I + i w C)^{-1} B, unit mass. Returns (len(w), n, ncol)."""
    n = K.shape[0]
    I = np.eye(n)
    return np.array([np.linalg.solve(K - wk ** 2 * I + 1j * wk * C, B) for wk in w])


def frf_set(K, C, Phi, b, g, w):
    """Full and reduced (Galerkin on Phi) responses to unit forcing along b."""
    Xf = frf_cols(K, C, w, b[:, None])[:, :, 0]
    Kr, Cr, br = Phi.T @ K @ Phi, Phi.T @ C @ Phi, Phi.T @ b
    Xr = frf_cols(Kr, Cr, w, br[:, None])[:, :, 0] @ Phi.T
    return Xf, Xr


def errs(Xf, Xr, b, g):
    ex = np.linalg.norm(Xr - Xf, axis=1) / np.linalg.norm(Xf, axis=1)
    eg = np.abs((Xr - Xf) @ g) / np.abs(Xf @ g)
    eb = np.abs((Xr - Xf) @ b) / np.abs(Xf @ b)
    return ex, eg, eb
# -----------------------------------------------------


def res(Q, v):
    return float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))


def max_angle_deg(A, B):
    Qa, _ = np.linalg.qr(A); Qb, _ = np.linalg.qr(B)
    return float(np.degrees(np.arcsin(min(1.0, np.linalg.norm(Qa @ Qa.T - Qb @ Qb.T, 2)))))


def clusters_of(w, tol=1e-6):
    out, i = [], 0
    while i < len(w):
        j = i + 1
        while j < len(w) and abs(w[j] - w[i]) < tol * max(abs(w[i]), 1e-300):
            j += 1
        if j - i > 1:
            out.append(list(range(i, j)))
        i = j
    return out


def rotate_clusters(V, cl, rng):
    Vr = V.copy()
    for c in cl:
        th = rng.uniform(0, np.pi)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        assert len(c) == 2
        Vr[:, c] = V[:, c] @ R
    return Vr


def lin_metrics(K, C, b, g, Om, X, Q, Xf_b, Xf_g, Hgg_full, wband):
    """All per-size metric values on the engine's basis: gatecore.galerkin_rom orthonormalizes its input by QR,
    so the metrics use the same Q = qr(input)."""
    Q = np.linalg.qr(np.asarray(Q, float))[0]
    P = Q.shape[1]
    Kr, Cr = Q.T @ K @ Q, Q.T @ C @ Q
    E = 1.0 - np.linalg.norm(X - Q @ (Q.T @ X)) ** 2 / np.linalg.norm(X) ** 2
    Xf, Xr = frf_set(K, C, Q, b, g, np.array([Om]))
    ex, eg, eb = errs(Xf, Xr, b, g)
    # g-forced whole-field errors at 0, Om, 2Om, 3Om
    egs = []
    for wk in (0.0, Om, 2 * Om, 3 * Om):
        xf = Xf_g[wk]
        xr = Q @ np.linalg.solve(Kr - wk ** 2 * np.eye(P) + 1j * wk * Cr, Q.T @ g)
        egs.append(float(np.linalg.norm(xr - xf) / np.linalg.norm(xf)))
    # drive-point loop error over the band
    gr = Q.T @ g
    A = Kr[None, :, :] - (wband ** 2)[:, None, None] * np.eye(P)[None] + 1j * wband[:, None, None] * Cr[None]
    Hr = np.einsum('i,wi->w', gr, np.linalg.solve(A, np.broadcast_to(gr, (len(wband), P))[..., None])[..., 0])
    eL = float(np.sqrt(np.sum(np.abs(Hr - Hgg_full) ** 2) / np.sum(np.abs(Hgg_full) ** 2)))
    Kig = np.linalg.solve(K, g)
    return dict(E=float(E), e_x=float(ex[0]), e_gb=float(eg[0]), e_bb=float(eb[0]),
                eg0=egs[0], eg1=egs[1], eg2=egs[2], eg3=egs[3], e_L=eL,
                res_Kinv_g=res(Q, Kig), res_g=res(Q, g), res_Kg=res(Q, K @ g), res_b=res(Q, b))


def full_refs(K, C, b, g, Om):
    n = K.shape[0]
    Xf_b = np.linalg.solve(K - Om ** 2 * np.eye(n) + 1j * Om * C, b)
    Xf_g = {wk: np.linalg.solve(K - wk ** 2 * np.eye(n) + 1j * wk * C, g) for wk in (0.0, Om, 2 * Om, 3 * Om)}
    wband = np.linspace(0.0, 1.1 * 3 * Om, 8001)
    A = K[None] - (wband ** 2)[:, None, None] * np.eye(n)[None] + 1j * wband[:, None, None] * C[None]
    Hgg = np.einsum('i,wi->w', g, np.linalg.solve(A, np.broadcast_to(g, (len(wband), n))[..., None])[..., 0])
    return Xf_b, Xf_g, Hgg, wband


# ======================= membrane =======================
def free_decay_data(sys_full, mem, n_windows=12):
    """Lines copied from membrane_common.build_free_decay_bases (unchanged logic), returning the full union SVD,
    the stacked displacement snapshots and the order-36 truncations."""
    sm = mc.sm
    w, n = mem['w'], mem['n']
    V = mem['V']
    masters = list(range(8))
    e_per_mode = 2000.0
    dt = min(0.14, (2.0 * np.pi / float(w[-1])) / 4.0)
    T_tot = 100.0 * (2.0 * np.pi / float(w[0]))
    t = np.arange(0.0, T_tot, dt)
    F, X_pod = [], []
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
    Ua, s_union, _ = np.linalg.svd(np.hstack(F), full_matrices=False)
    P = n
    U_p = Ua[:, :P].copy()
    if U_p.shape[1] < P:
        for k in range(n):
            if U_p.shape[1] >= P:
                break
            v = V[:, k] - U_p @ (U_p.T @ V[:, k])
            if np.linalg.norm(v) > 1e-8:
                U_p = np.column_stack([U_p, v / np.linalg.norm(v)])
    Xs = np.vstack(X_pod).T
    Up, s_pod, _ = np.linalg.svd(Xs, full_matrices=False)
    return U_p, Up[:, :P], s_union, s_pod, Xs


def fp_basis(V, Vp, P):  # copied from membrane_rotation/build_sweep_bases.py
    Q = np.empty((V.shape[0], 0))
    for k in range(P):
        for cand in (V[:, k], Vp[:, k]):
            if Q.shape[1] >= P:
                break
            u = cand - Q @ (Q.T @ cand) if Q.shape[1] else cand.copy()
            if np.linalg.norm(u) > 1e-8:
                Q = np.column_stack([Q, u / np.linalg.norm(u)])
        if Q.shape[1] >= P:
            break
    return Q


def membrane_family(f, P, V, Vp, Kig, Kib, g, Kg):
    if f == 'MT':
        return V[:, :P].copy()
    if f == 'MF3':
        return mc.qr_cols([V[:, :P - 3], Kig, g, Kg], P)
    if f == 'MF2':
        return mc.qr_cols([V[:, :P - 2], Kig, g], P)
    if f == 'MS2':
        return mc.qr_cols([V[:, :P - 2], Kig, Kib], P)
    if f == 'MD':
        return mc.qr_cols([V[:, :P - 1], Kig], P)
    if f == 'FP':
        return fp_basis(V, Vp, P)
    if f == 'CB':
        return mc.qr_cols([Kig, Vp[:, :P - 1]], P)
    raise KeyError(f)


PMIN = {'MF3': 3, 'MF2': 2, 'MS2': 2}
MEM_FAM = ['MT', 'MF3', 'MF2', 'MS2', 'MD', 'FP', 'CB', 'BRso', 'BRfo', 'U', 'POD']
proto = json.load(open(S2 / 'membrane_protocol.json'))
mem = mc.build_membrane_system(**proto['m_args'])
K, V, w, g, b = mem['K'], mem['V'], mem['w'], mem['g'], mem['b']
n = mem['n']
Kig, Kib, Kg = np.linalg.solve(K, g), np.linalg.solve(K, b), K @ g
wp, Vp = mc.pinned_modes(K, g)
cl_free, cl_pin = clusters_of(w), clusters_of(wp)
assert cl_pin == [], cl_pin
OMS = {'185w1': float(proto['Om']), '110w7': 1.10 * float(w[6])}
rows, adm_rows, chk_rows = [], [], []
spectra = {'mem_w': w, 'mem_wp': wp}
for case in ('M1', 'M2'):
    sysd = mem['sys_' + case]
    C = sysd.C
    U36, POD36, s_union, s_pod, Xs = free_decay_data(sysd, mem)
    spectra[f'mem_{case}_s_union'] = s_union; spectra[f'mem_{case}_s_pod'] = s_pod
    # checks against the stored sweep bases and the function itself
    swb = np.load(TREE / 'part2_compute_2026-12-07/membrane_rotation' / f'bases_sweep_{case}.npz')
    for P in (11, 13):
        for f, M36 in (('U', U36), ('POD', POD36)):
            key = f'SW_{f}_P{P}'
            if key in swb.files:
                chk_rows.append(dict(system='membrane', case=case, check=f'{f}{P} vs stored {key}', max_angle_deg=max_angle_deg(M36[:, :P], swb[key])))
    st = np.load(TREE / 'stage2_fe_beam_2026-12-06' / f'bases_{case}.npz')
    chk_rows.append(dict(system='membrane', case=case, check='U12 vs stage-2 U12', max_angle_deg=max_angle_deg(U36[:, :12], st['U12'])))
    chk_rows.append(dict(system='membrane', case=case, check='POD12 vs stage-2 POD12', max_angle_deg=max_angle_deg(POD36[:, :12], st['POD12'])))
    hsv_store = {}
    for Omtag, Om in OMS.items():
        Xf_b, Xf_g, Hgg, wband = full_refs(K, C, b, g, Om)
        for f in MEM_FAM:
            for P in range(PMIN.get(f, 1), n + 1):
                admissible, flag, ang = True, '', ''
                if f in ('U', 'POD'):
                    Q = (U36 if f == 'U' else POD36)[:, :P]
                    flag = 'member_dependent'
                elif f in ('BRso', 'BRfo'):
                    try:
                        BRfo, BRso = mc.build_br_bases(K, C, b, g, P=P)
                        Q = BRso if f == 'BRso' else BRfo
                        if Q.shape[1] != P:
                            raise ValueError('rank')
                    except Exception as e:  # not buildable at this P
                        rows.append(dict(system='membrane', case=case, Om_tag=Omtag, Om=Om, family=f, P=P, buildable=False,
                                         admissible=False, flag=f'not buildable: {e}'))
                        continue
                else:
                    try:
                        Q = membrane_family(f, P, V, Vp, Kig, Kib, g, Kg)
                    except AssertionError:  # rule's own rank check fails near P = n
                        rows.append(dict(system='membrane', case=case, Om_tag=Omtag, Om=Om, family=f, P=P, buildable=False,
                                         admissible=False, flag='not buildable: qr_cols rank check'))
                        continue
                    if Omtag == '185w1':
                        angs = []
                        for k in (1, 2, 3):
                            Vr = rotate_clusters(V, cl_free, np.random.default_rng(20261207 + k))
                            try:
                                angs.append(max_angle_deg(Q, membrane_family(f, P, Vr, Vp, Kig, Kib, g, Kg)))
                            except AssertionError:
                                angs.append(90.0)
                        ang = max(angs)
                        admissible = ang < 1e-6
                        adm_rows.append(dict(system='membrane', case=case, family=f, P=P, max_rot_angle_deg=ang, admissible=admissible))
                    else:
                        a = [r for r in adm_rows if r['case'] == case and r['family'] == f and r['P'] == P][0]
                        ang, admissible = a['max_rot_angle_deg'], a['admissible']
                m = lin_metrics(K, C, b, g, Om, Xs, Q, Xf_b, Xf_g, Hgg, wband)
                rows.append(dict(system='membrane', case=case, Om_tag=Omtag, Om=Om, family=f, P=P, buildable=True,
                                 admissible=admissible, flag=flag, max_rot_angle_deg=ang, **m))
        print('membrane', case, Omtag, 'done', flush=True)

# ======================= chain =======================
ST = PAPER / 'fix_exploration_2026-11-10/full_revised_study'
PLAN = json.load(open(ST / 'protocol.json'))
N = 40
Kc = np.diag(np.full(N, 2.0176)) - np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1)
wc = np.sqrt(np.linalg.eigvalsh(Kc)); al = .02 * wc[0] * wc[2] / (wc[0] + wc[2]); be = .02 / (wc[0] + wc[2])
Cc = al * np.eye(N) + be * Kc; gch = np.eye(N)[:, 28]; bch = np.eye(N)[:, 20]
Omc = float(PLAN['Om'])
chk_rows.append(dict(system='chain', case='Rayleigh', check='Om / w1', max_angle_deg=Omc / wc[0]))
DATA = PAPER / 'code_archive_v1/data'
# --- lines of p_sweep/build_sweep_bases.py (unchanged logic) ---
w2, Vc = np.linalg.eigh(Kc)
Kigc = np.linalg.solve(Kc, gch); Kifc = np.linalg.solve(Kc, bch)
keep = [i for i in range(N) if i != 28]; wp2c, Vpc = np.linalg.eigh(Kc[np.ix_(keep, keep)]); Pm = np.zeros((N, N - 1)); Pm[keep, :] = Vpc
d = np.load(DATA / 'freedecay/rin_S5.npz'); Xd, Vel = d['disp'], d['vel']
Sx, Sv = Xd.T @ Xd / len(Xd), Vel.T @ Vel / len(Vel)
ev, Ue = np.linalg.eigh(Sx); o = np.argsort(ev)[::-1]; ev, Ue = ev[o], Ue[:, o]
kp = ev > 1e-10 * ev[0]; Ur = Ue[:, kp]; mu, chi = sl.eigh(Ur.T @ Sv @ Ur, Ur.T @ Sx @ Ur); Phi = Sx @ (Ur @ chi)
z = np.load(DATA / 'exploration/identified_shapes.npz'); sh = z['shape']
det = json.load(open(DATA / 'exploration/candidate_diagnostics.json'))['selections']['all']['details']; track = {1: 0, 3: 1, 4: 2, 5: 3}
F = []
for dd in det:
    M = np.array([sh[wi][track[dd['mode']], :] for wi in dd['windows']]).T; M /= np.linalg.norm(M, axis=0)
    U_, s_, _ = np.linalg.svd(M, full_matrices=False); F.append(U_[:, :int((s_ / s_[0] > 1e-3).sum())])
Ua, sa, _ = np.linalg.svd(np.hstack(F), full_matrices=False)


def orth(cols, P):
    Q, R = np.linalg.qr(np.column_stack(cols)); assert Q.shape[1] == P and np.abs(np.diag(R)).min() > 1e-8 * np.abs(np.diag(R)).max(); return Q


def svd_orth(cols, P):
    Rw = np.column_stack(cols); Q, s, _ = np.linalg.svd(Rw / np.linalg.norm(Rw, axis=0), full_matrices=False); assert Q.shape[1] == P and s[-1] > 1e-9; return Q
# ---------------------------------------------------------------


def chain_family(f, P):
    if f == 'MT': return Vc[:, :P].copy()
    if f == 'MD': return orth([Vc[:, :P - 1], Kigc], P)
    if f == 'POD': return Ue[:, :P].copy()
    if f == 'SOD': return np.linalg.qr(Phi[:, :P])[0]
    if f == 'CB': return svd_orth([Kigc, Pm[:, :P - 1]], P)
    if f == 'MS2': return orth([Vc[:, :P - 2], Kigc, Kifc], P)
    if f == 'MF2': return orth([Vc[:, :P - 2], Kigc, gch], P)
    if f == 'MF3': return orth([Vc[:, :P - 3], Kigc, gch, Kc @ gch], P)
    if f == 'U': return Ua[:, :P].copy()
    raise KeyError(f)


CH_FAM = ['MF3', 'U', 'MF2', 'MT', 'MD', 'POD', 'SOD', 'CB', 'MS2']
PMAXC = {'U': Ua.shape[1], 'SOD': Phi.shape[1], 'POD': N}
assert clusters_of(np.sqrt(w2)) == [] and clusters_of(np.sqrt(wp2c)) == []
spectra.update(chain_w=np.sqrt(w2), chain_wp=np.sqrt(wp2c), chain_s_union=sa, chain_s_pod=np.sqrt(np.maximum(ev, 0)))
swc = np.load(TREE / 'part2_compute_2026-12-07/p_sweep/sweep_bases.npz')
Xf_b, Xf_g, Hgg, wband = full_refs(Kc, Cc, bch, gch, Omc)
XdT = Xd.T
for f in CH_FAM:
    for P in range(PMIN.get(f, 1), PMAXC.get(f, N) + 1):
        try:
            Q = chain_family(f, P)
        except AssertionError as e:
            rows.append(dict(system='chain', case='Rayleigh', Om_tag='205w1', Om=Omc, family=f, P=P, buildable=False, admissible=False, flag='not buildable'))
            continue
        key = f'{f}{P}' if f in ('MT', 'MD', 'POD', 'SOD', 'CB', 'U') else f'{f}_{P}'
        if key in swc.files:
            chk_rows.append(dict(system='chain', case='Rayleigh', check=f'{key} vs p_sweep', max_angle_deg=max_angle_deg(Q, swc[key])))
        m = lin_metrics(Kc, Cc, bch, gch, Omc, XdT, Q, Xf_b, Xf_g, Hgg, wband)
        rows.append(dict(system='chain', case='Rayleigh', Om_tag='205w1', Om=Omc, family=f, P=P, buildable=True, admissible=True, flag='', max_rot_angle_deg='', **m))
print('chain done', flush=True)

keys = []
for r in rows:
    for k in r:
        if k not in keys:
            keys.append(k)
with open(OUT / 'metrics_all.csv', 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
with open(OUT / 'admissibility.csv', 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(adm_rows[0])); wr.writeheader(); wr.writerows(adm_rows)
with open(OUT / 'basis_checks.csv', 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(chk_rows[0])); wr.writeheader(); wr.writerows(chk_rows)
np.savez(OUT / 'spectra.npz', **spectra)
print('rows', len(rows), 'adm', len(adm_rows), 'checks', len(chk_rows))
