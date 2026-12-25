"""Track 7 (leverage-matched placebo) bases, P = 12 throughout, built in the slots of track 2 (g_knockout/build_gko_bases.py).
g = e_29 (spring direction), F = {K^-1 g, g, K g}. lev29(basis) = |Q^T e_29|^2. Because g = e_29, lev29 = 1 <=> g in the span.
For a kept base B: r = (I - P_B) g (leverage residual); F' = (I - P_B) span F; F'0 = the part of F' orthogonal to r.
Random draws R_s = default_rng(20261207 + s).standard_normal((40, 3)), s = 1, 2, 3 (track 2's draws).
Primary arm A3 (base B = linear modes V1..V9; fill = next linear modes):
  FG_A3        V1..V11 + g                          (factorial cell 'g only'; one-column swap of MT12 (V12 -> g) and of MD12 (K^-1 g -> g))
  FKg_A3       V1..V11 + K g                        (factorial cell 'K g only')
  L1_A3_R{s}   V1..V9 + g + R_s[:, 0:2]             (leverage-matched placebo: track-2 A3_R{s} with R_s[:, 2] -> g)
  PAIR_A3_R{s} V1..V9 + g + K^-1 g + R_s[:, 0]      (one-column swap of L1_A3_R{s} (R_s[:, 1] -> K^-1 g) and of M9F3 (K g -> R_s[:, 0]))
  L3_A3_K      B + (I - P_B)(I - P_r) span{K^-1 g, g, K g, K^2 g}  (3 columns; lev29 = base lev; holds no family member)
  L3_A3_R{s}   B + F'0 (2 columns) + R_s[:, 0] projected off B, r and F'  (lev29 = base lev)
  L2_A3_loc    B + e_28, e_29, e_30                 (= g + K g + (e_28 - e_30); one-column contrast with KO_M9F3_Kig)
Noise floor (span unchanged, coordinates rotated by a random orthogonal 12 x 12 matrix O = qr(default_rng(20261208).standard_normal((12, 12)))):
  ROT_M9F3, ROT_M10F2, ROT_KO_M9F3_Kig
Dose (descriptive):
  DOSE_lev090, DOSE_lev099  V1..V11 + c, c = cos(t) u12 + sin(t) rh, u12 = V12 (orthogonal to V1..V11), rh = normalized (I - P_{V1..V11}) g,
                            t chosen so lev29 = 0.90 and 0.99 (t = 0 gives MT12, t = 90 deg gives FG_A3)
  DOSE_Kig01   V1..V10 + g + c, c = cos(t) kh + sin(t) u, kh = normalized (I - P_{V1..V10, g}) K^-1 g, u = normalized V11 residual off
               (V1..V10, g, kh); t chosen so res(K^-1 g) = 0.01 (t = 0 gives M10F2)
Secondary arms (descriptive): L1_P3_n = POD1..POD11 + g; L1_P3_R{s} = POD1..POD9 + g + R_s[:, 0:2]; L1_C2_R{s} = K^-1 g + pinned 1..9 + g + R_s[:, 0].
Every basis is the QR of its column list (galerkin_rom re-orthonormalizes by QR; results depend on the span only, up to rounding).
Also writes lev_geometry.csv for the new and reference bases: lev29, residuals of K^-1 g, g, K g, K^2 g, subspace angles, and the
compliance covariates: static compliance error at the spring, e_st = 1 - g^T Q (Q^T K Q)^-1 Q^T g / g^T K^-1 g, and relative receptance
errors |H_r - H| / |H| for (29 <- 29) and (29 <- 21) at Omega, 2 Omega, 3 Omega, H(w) = (K - w^2 I + i w C)^-1, H_r = Q (Q^T (K - w^2 I + i w C) Q)^-1 Q^T."""
import numpy as np, scipy.linalg as sl, csv, sys
from pathlib import Path
H = Path(__file__).resolve().parent
T = Path(__import__('os').environ['STUDY_WORKSPACE'])
L = dict(np.load(T / 'bundle_svd_check_2026-11-12/ladder_bases.npz')); A = dict(np.load(T / 'apriori_comparator_2026-11-16/apriori_bases.npz')); A3 = dict(np.load(T / 'apriori_comparator_2026-11-16/apriori_bases3.npz'))
GK = dict(np.load(H.parent / 'g_knockout_ref/gko_bases.npz'))
N = 40; K = np.diag(np.full(N, 2.0176)) - np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1); w2, V = np.linalg.eigh(K)
w = np.sqrt(w2); al = .02 * w[0] * w[2] / (w[0] + w[2]); be = .02 / (w[0] + w[2]); C = al * np.eye(N) + be * K   # as engine.model
OM = 0.31404767
assert np.degrees(sl.subspace_angles(V[:, :12], L['MT12'])).max() < 1e-6
E = np.eye(N); g = E[:, 28]; Kig = np.linalg.solve(K, g); Kg = K @ g; K2g = K @ Kg
keep = [i for i in range(N) if i != 28]; wp2, Vp = np.linalg.eigh(K[np.ix_(keep, keep)]); Pn = np.zeros((N, N - 1)); Pn[keep, :] = Vp
assert np.degrees(sl.subspace_angles(np.column_stack([Kig, Pn[:, :11]]), A3['CB12'])).max() < 1e-6
POD = L['POD12']
R = {s: np.random.default_rng(20261207 + s).standard_normal((N, 3)) for s in (1, 2, 3)}
for s in (1, 2, 3):   # same draws as track 2
    assert np.degrees(sl.subspace_angles(np.column_stack([V[:, :9], R[s]]), GK[f'A3_R{s}'])).max() < 1e-6
def orth(cols):
    X = np.column_stack(cols); Q, Rr = np.linalg.qr(X); d = np.abs(np.diag(Rr)); assert Q.shape[1] == 12 and d.min() > 1e-8 * d.max(), (X.shape, d.min() / d.max()); return Q
def perp(Q, X):
    X = X[:, None] if X.ndim == 1 else X; return X - Q @ (Q.T @ X)
def onb(X, k):
    U, s, _ = np.linalg.svd(X, full_matrices=False); assert s[k - 1] > 1e-8 * s[0], s; return U[:, :k]
def unit(v): return v / np.linalg.norm(v)
def parts(Bcols, fam):
    QB = np.linalg.qr(Bcols)[0]; rh = unit(perp(QB, g)[:, 0]); Fp = perp(QB, np.column_stack(fam)); Fp0 = Fp - np.outer(rh, rh @ Fp)
    return QB, rh, Fp, Fp0
def third_random(QB, rh, Fp, x):
    Qz = np.linalg.qr(np.column_stack([QB, rh, onb(Fp, Fp.shape[1])]))[0]; return perp(Qz, x)[:, 0]
res = lambda Q, v: float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))
lev = lambda Q: float(np.sum(np.linalg.qr(Q)[0][28] ** 2))
B = {}
V9 = V[:, :9]
# --- primary arm A3
B['FG_A3'] = orth([V[:, :11], g]); B['FKg_A3'] = orth([V[:, :11], Kg])
for s in (1, 2, 3):
    B[f'L1_A3_R{s}'] = orth([V9, g, R[s][:, 0:2]]); B[f'PAIR_A3_R{s}'] = orth([V9, g, Kig, R[s][:, 0:1]])
_, _, Fk, Fk0 = parts(V9, [Kig, g, Kg, K2g]); B['L3_A3_K'] = orth([V9, onb(Fk0, 3)])
QB, rh, Fp, Fp0 = parts(V9, [Kig, g, Kg]); F0 = onb(Fp0, 2)
for s in (1, 2, 3): B[f'L3_A3_R{s}'] = orth([V9, F0, third_random(QB, rh, Fp, R[s][:, 0])])
B['L2_A3_loc'] = orth([V9, E[:, 27], E[:, 28], E[:, 29]])
# --- noise floor
O = np.linalg.qr(np.random.default_rng(20261208).standard_normal((12, 12)))[0]
for nm, Q0 in (('M9F3', A['KRY12b']), ('M10F2', A['KRY12a']), ('KO_M9F3_Kig', GK['KO_M9F3_Kig'])):
    B[f'ROT_{nm}'] = np.linalg.qr(Q0)[0] @ O
# --- dose
Q11 = V[:, :11]; u12 = V[:, 11]; rh11 = unit(perp(Q11, g)[:, 0]); l0 = lev(Q11)
for tag, tgt in (('090', 0.90), ('099', 0.99)):
    # lev(Q11 + c) = l0 + (1 - l0) (c . rh11)^2 for unit c orthogonal to Q11; c = cos t u12 + sin t rh11' with rh11' = unit(rh11 - (rh11.u12) u12)
    a = rh11 @ u12; rp = unit(rh11 - a * u12)
    ts = np.linspace(0, np.pi / 2, 200001); vals = l0 + (1 - l0) * (np.cos(ts) * a + np.sin(ts) * (rp @ rh11)) ** 2   # |r|^2 = 1 - l0
    t = ts[np.argmin(np.abs(vals - tgt))]; B[f'DOSE_lev{tag}'] = orth([Q11, np.cos(t) * u12 + np.sin(t) * rp])
Q10g = np.linalg.qr(np.column_stack([V[:, :10], g]))[0]; kp = perp(Q10g, Kig)[:, 0]; kh = unit(kp)
u = unit(perp(np.linalg.qr(np.column_stack([Q10g, kh]))[0], V[:, 10])[:, 0])
# res(K^-1 g) = |kp| sin t / |K^-1 g| for c = cos t kh + sin t u
t = np.arcsin(0.01 * np.linalg.norm(Kig) / np.linalg.norm(kp)); B['DOSE_Kig01'] = orth([V[:, :10], g, np.cos(t) * kh + np.sin(t) * u])
# --- secondary arms
B['L1_P3_n'] = orth([POD[:, :11], g])
for s in (1, 2, 3):
    B[f'L1_P3_R{s}'] = orth([POD[:, :9], g, R[s][:, 0:2]]); B[f'L1_C2_R{s}'] = orth([Kig, Pn[:, :9], g, R[s][:, 0:1]])
ORDER = ['FG_A3', 'FKg_A3', 'L1_A3_R1', 'L1_A3_R2', 'L1_A3_R3', 'PAIR_A3_R1', 'PAIR_A3_R2', 'PAIR_A3_R3', 'ROT_M9F3', 'ROT_M10F2', 'ROT_KO_M9F3_Kig',
         'L3_A3_K', 'L3_A3_R1', 'L3_A3_R2', 'L3_A3_R3', 'L2_A3_loc', 'DOSE_lev090', 'DOSE_lev099', 'DOSE_Kig01',
         'L1_P3_n', 'L1_P3_R1', 'L1_P3_R2', 'L1_P3_R3', 'L1_C2_R1', 'L1_C2_R2', 'L1_C2_R3']
assert sorted(ORDER) == sorted(B)
ref = dict(M9F3=A['KRY12b'], M10F2=A['KRY12a'], U12a=L['U12a'], FP12=A3['LP12'], MT12=L['MT12'], MD12=L['MD12'], POD12=POD, CB12=A3['CB12'],
           **{k: GK[k] for k in GK if k != 'KO_M10F2_Kig'})
def receptance(Q, wf):
    D = K - wf ** 2 * np.eye(N) + 1j * wf * C
    Hf = np.linalg.solve(D, E[:, [28, 20]]); Qo = np.linalg.qr(Q)[0]; Hr = Qo @ np.linalg.solve(Qo.T @ D @ Qo, Qo.T @ E[:, [28, 20]])
    return [abs(Hr[28, 0] - Hf[28, 0]) / abs(Hf[28, 0]), abs(Hr[28, 1] - Hf[28, 1]) / abs(Hf[28, 1])]
rows = []
for k, Q in list(B.items()) + list(ref.items()):
    Q = np.linalg.qr(Q)[0]
    est = 1 - (g @ Q @ np.linalg.solve(Q.T @ K @ Q, Q.T @ g)) / (g @ Kig)
    row = dict(basis=k, new=int(k in B), lev29=lev(Q), res_Kinv_g=res(Q, Kig), res_g=res(Q, g), res_Kg=res(Q, Kg), res_K2g=res(Q, K2g),
               max_angle_to_M9F3_deg=float(np.degrees(sl.subspace_angles(Q, A['KRY12b'])).max()), max_angle_to_MT12_deg=float(np.degrees(sl.subspace_angles(Q, L['MT12'])).max()),
               max_freq_rad=float(np.sqrt(np.linalg.eigvalsh(Q.T @ K @ Q).max())), e_static29=float(est))
    for h in (1, 2, 3):
        e1, e2 = receptance(Q, h * OM); row[f'e_H29_29_h{h}'] = float(e1); row[f'e_H29_21_h{h}'] = float(e2)
    rows.append(row)
if __name__ == '__main__' and 'nosave' not in sys.argv:
    np.savez(H / 'lev_bases.npz', **B)
    with open(H / 'lev_geometry.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); [wr.writerow(r) for r in rows]
for r in rows:
    print(f"{r['basis']:16s} {r['new']} lev {r['lev29']:.3f} rKig {r['res_Kinv_g']:.3f} rg {r['res_g']:.3f} rKg {r['res_Kg']:.3f} est {r['e_static29']:.2e} eH1 {r['e_H29_29_h1']:.2e} eH2 {r['e_H29_29_h2']:.2e} eH3 {r['e_H29_29_h3']:.2e}")
