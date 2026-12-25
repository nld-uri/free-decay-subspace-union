"""Track 5, addendum 02: basis-size sweep on the membrane. Builds every family at P = 10..16 by its own
stage-2 rule (membrane_common.py unchanged), computes e_x, e_g, e_b at Omega with track 4's FRF formulas
(frf_cols, frf_set, errs copied unchanged from br12_frf/frf_check.py), flags cluster cuts, and records which
units are reused from stored or rotation-study census records. Writes bases_sweep_<case>.npz and sweep_geometry.csv."""
import os
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import sys, json, csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
S2 = Path(os.environ['STAGE2_DIR'])
sys.path.insert(0, str(S2))
import membrane_common as mc  # noqa: E402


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


proto = json.load(open(S2 / 'membrane_protocol.json'))
mem = mc.build_membrane_system(**proto['m_args'])
K, V, w, g, b = mem['K'], mem['V'], mem['w'], mem['g'], mem['b']
Kig, Kib, Kg = np.linalg.solve(K, g), np.linalg.solve(K, b), K @ g
wp, Vp = mc.pinned_modes(K, g)
Om = float(proto['Om'])
PS = [10, 11, 12, 13, 14, 15, 16]
clusters, i = [], 0
while i < len(w):
    j = i + 1
    while j < len(w) and abs(w[j] - w[i]) < 1e-6 * w[i]:
        j += 1
    if j - i > 1:
        clusters.append(list(range(i, j)))
    i = j
cut_n = {c[-1] for c in clusters}  # keeping n modes cuts a pair when n equals the index of a pair's second member
cuts = lambda nmodes: nmodes in cut_n


def fp_basis(P):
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


def angles_deg(A, B):
    """Largest principal angle from the projector difference (sin form; accurate near zero)."""
    Qa, _ = np.linalg.qr(A); Qb, _ = np.linalg.qr(B)
    return np.array([np.degrees(np.arcsin(min(1.0, np.linalg.norm(Qa @ Qa.T - Qb @ Qb.T, 2))))])


STAGE2_NAME = {('MT', 12): 'MT12', ('MF3', 12): 'M9F3', ('MF2', 12): 'M10F2', ('MS2', 12): 'M10S2', ('MD', 12): 'MD12',
               ('FP', 12): 'FP12', ('CB', 12): 'CB12', ('BRso', 12): 'BR12_so', ('BRfo', 12): 'BR12_fo', ('U', 12): 'U12', ('POD', 12): 'POD12'}
ROT_NAME = {('MF2', 11): 'M9F2', ('MF2', 13): 'M11F2', ('MS2', 11): 'M9S2', ('MS2', 13): 'M11S2', ('MT', 11): 'MT11', ('MT', 13): 'MT13'}
FP_CUT = {11: True, 16: True}  # from the three-rotation test stated in addendum 02
res = lambda Q, v: float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))
rows = []
for case in ('M1', 'M2'):
    sysd = mem['sys_' + case]
    C = sysd.C
    st = np.load(S2 / f'bases_{case}.npz')
    rot = np.load(OUT / f'bases_rot_{case}.npz')
    bases = {}
    for P in PS:
        U, POD, dec = mc.build_free_decay_bases(sysd, mem, energy_scale=proto['decay_energy'], P=P)
        BRfo, BRso = mc.build_br_bases(K, C, b, g, P=P)
        fam = {
            'MT': (V[:, :P].copy(), cuts(P)),
            'MF3': (mc.qr_cols([V[:, :P - 3], Kig, g, Kg], P), cuts(P - 3)),
            'MF2': (mc.qr_cols([V[:, :P - 2], Kig, g], P), cuts(P - 2)),
            'MS2': (mc.qr_cols([V[:, :P - 2], Kig, Kib], P), cuts(P - 2)),
            'MD': (mc.qr_cols([V[:, :P - 1], Kig], P), cuts(P - 1)),
            'FP': (fp_basis(P), FP_CUT.get(P, False)),
            'CB': (mc.qr_cols([Kig, Vp[:, :P - 1]], P), False),
            'BRso': (BRso, False),
            'BRfo': (BRfo, False),
            'U': (U, True),
            'POD': (POD, True),
        }
        for f, (Q, cut) in fam.items():
            assert Q.shape[1] == P, (f, P, Q.shape)
            Xf, Xr = frf_set(K, C, Q, b, g, np.array([Om]))
            ex, eg, eb = errs(Xf, Xr, b, g)
            reuse, ang = '', ''
            if (f, P) in STAGE2_NAME:
                reuse = 'stored:' + STAGE2_NAME[(f, P)]; ang = float(angles_deg(Q, st[STAGE2_NAME[(f, P)]]).max())
            elif (f, P) in ROT_NAME:
                reuse = ROT_NAME[(f, P)]; ang = float(angles_deg(Q, rot[ROT_NAME[(f, P)]]).max())
            unit = f'SW_{f}_P{P}'
            if not reuse:
                bases[unit] = Q
            rows.append(dict(case=case, family=f, P=P, unit=unit, reuse_from=reuse, reuse_max_angle_deg=ang,
                             cuts_cluster=cut, union_rank_1e6=dec['rank_1e6'] if f == 'U' else '',
                             u_filled=(f == 'U' and dec['rank_1e6'] < P),
                             e_x=float(ex[0]), e_g=float(eg[0]), e_b=float(eb[0]),
                             res_g=res(Q, g), res_Kinv_g=res(Q, Kig), res_Kg=res(Q, Kg), res_b=res(Q, b)))
    np.savez(OUT / f'bases_sweep_{case}.npz', **bases)
    print(case, 'new units', len(bases))
with open(OUT / 'sweep_geometry.csv', 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
bad = [r for r in rows if r['reuse_from'] and r['reuse_max_angle_deg'] > 1e-8]
print('reuse checks failing (> 1e-8 deg):', [(r['case'], r['unit'], r['reuse_max_angle_deg']) for r in bad])
