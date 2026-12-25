"""Bases for the g knock-out / placebo track (P = 12 throughout). Linear model and spring location only, except POD (stored POD12 columns).
g = e_29 (spring), m = e_12 (mirror mass: |V_k[11]| = |V_k[28]| for every linear mode of the symmetric chain), F = {K^-1 g, g, K g}, Fm = {K^-1 m, m, K m}.
Random directions: rng = numpy.random.default_rng(20261207 + s), s = 1, 2, 3; one 40 x 3 standard-normal draw per seed; the 1-, 2- and 3-direction arms use its first 1, 2, 3 columns.
Every basis is the QR of its column list (galerkin_rom re-orthonormalizes; results depend on the span only)."""
import numpy as np, json, scipy.linalg as sl
from pathlib import Path
H = Path(__file__).resolve().parent
T = Path(__import__('os').environ['STUDY_WORKSPACE'])
L = dict(np.load(T / 'bundle_svd_check_2026-11-12/ladder_bases.npz')); A = dict(np.load(T / 'apriori_comparator_2026-11-16/apriori_bases.npz')); A3 = dict(np.load(T / 'apriori_comparator_2026-11-16/apriori_bases3.npz'))
N = 40; K = np.diag(np.full(N, 2.0176)) - np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1); w2, V = np.linalg.eigh(K)
assert np.degrees(sl.subspace_angles(V[:, :12], L['MT12'])).max() < 1e-6
g = np.eye(N)[:, 28]; m = np.eye(N)[:, 11]; Kig, Kim = np.linalg.solve(K, g), np.linalg.solve(K, m)
assert np.allclose(np.abs(V[11]), np.abs(V[28]))
keep = [i for i in range(N) if i != 28]; wp2, Vp = np.linalg.eigh(K[np.ix_(keep, keep)]); Pn = np.zeros((N, N - 1)); Pn[keep, :] = Vp
assert np.degrees(sl.subspace_angles(np.column_stack([Kig, Pn[:, :11]]), A3['CB12'])).max() < 1e-6
POD = L['POD12']
R = {s: np.random.default_rng(20261207 + s).standard_normal((N, 3)) for s in (1, 2, 3)}
def orth(cols):
    X = np.column_stack(cols); Q, Rr = np.linalg.qr(X); d = np.abs(np.diag(Rr)); assert Q.shape[1] == 12 and d.min() > 1e-8 * d.max(); return Q
B = {}
# Arm A1: base = linear modes 1-10 + K^-1 g, one added direction (x = g gives M10F2, x = mode 11 gives MD12; both stored)
B['A1_m12'] = orth([V[:, :10], Kig, m])
for s in (1, 2, 3): B[f'A1_R{s}'] = orth([V[:, :10], Kig, R[s][:, :1]])
# Arm A3: base = linear modes 1-9, three added directions (F gives M9F3, modes 10-12 give MT12; both stored)
B['A3_Fm'] = orth([V[:, :9], Kim, m, K @ m])
for s in (1, 2, 3): B[f'A3_R{s}'] = orth([V[:, :9], R[s]])
# Arm P3: base = POD modes 1-9 of the decay, three added directions (POD 10-12 gives POD12, stored)
B['P3_F'] = orth([POD[:, :9], Kig, g, K @ g]); B['P3_Fm'] = orth([POD[:, :9], Kim, m, K @ m])
for s in (1, 2, 3): B[f'P3_R{s}'] = orth([POD[:, :9], R[s]])
# Arm C2: base = Craig-Bampton K^-1 g + pinned modes 1-9, two added directions (pinned 10-11 gives CB12, stored)
B['C2_gKg'] = orth([Kig, Pn[:, :9], g, K @ g])
for s in (1, 2, 3): B[f'C2_R{s}'] = orth([Kig, Pn[:, :9], R[s][:, :2]])
# Knock-outs of single family members, replaced by the next linear mode
B['KO_M9F3_g'] = orth([V[:, :10], Kig, K @ g])        # M9F3 without g
B['KO_M9F3_Kig'] = orth([V[:, :10], g, K @ g])        # M9F3 without K^-1 g
B['KO_M10F2_Kig'] = orth([V[:, :11], g])              # M10F2 without K^-1 g
# Full knock-outs of the data-built and limit-built g-holding bases: keep the 9-dim subspace of the basis nearest linear modes 1-9
# (projection of modes 1-9 onto the basis), drop the rest, add linear modes 10-12. (For M9F3 and M10F2 this rule returns MT12 exactly; stored.)
for nm, Q0 in (('U12a', L['U12a']), ('FP12', A3['LP12'])):
    Q0 = np.linalg.qr(Q0)[0]; B[f'KO_{nm}'] = orth([Q0 @ (Q0.T @ V[:, :9]), V[:, 9:12]])
np.savez(H / 'gko_bases.npz', **B)
res = lambda Q, v: float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))
ref = dict(M9F3=A['KRY12b'], M10F2=A['KRY12a'], U12a=L['U12a'], FP12=A3['LP12'], MT12=L['MT12'], MD12=L['MD12'], POD12=POD, CB12=A3['CB12'])
rows = []
for k, Q in list(B.items()) + list(ref.items()):
    Q = np.linalg.qr(Q)[0]
    rows.append(dict(basis=k, lev29=float(np.sum(Q[28] ** 2)), res_Kinv_g=res(Q, Kig), res_g=res(Q, g), res_Kg=res(Q, K @ g), lev12=float(np.sum(Q[11] ** 2)),
                     max_angle_to_M9F3_deg=float(np.degrees(sl.subspace_angles(Q, A['KRY12b'])).max()), max_angle_to_MT12_deg=float(np.degrees(sl.subspace_angles(Q, L['MT12'])).max()),
                     max_freq_rad=float(np.sqrt(np.linalg.eigvalsh(Q.T @ K @ Q).max()))))
import csv
with open(H / 'gko_geometry.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); [w.writerow(r) for r in rows]
for r in rows: print(f"{r['basis']:14s} lev29 {r['lev29']:.3f} rKig {r['res_Kinv_g']:.3f} rg {r['res_g']:.3f} rKg {r['res_Kg']:.3f} lev12 {r['lev12']:.3f} wmax {r['max_freq_rad']:.3f}")
