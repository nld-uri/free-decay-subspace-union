"""Track 1 (R2-07) basis-size sweep: build every basis at P = 9..16 by the paper's own construction rules,
and compare each with the stored matrix of the same rule where one exists (max principal angle).
Rules (copied from build_apriori*.py, build_sod.py, build_ladder.py; g = e_29, f = e_21, unit masses):
  MT_P  : linear modes 1..P
  MD_P  : linear modes 1..P-1 + K^-1 g
  POD_P : leading P POD modes of the accepted free decay (rin_S5.npz, second moments about zero)
  SOD_P : the P smoothest global SOD modes of the same decay (QR of Phi[:, :P])
  CB_P  : K^-1 g + pinned-chain modes 1..P-1 (Craig-Bampton, spring mass the only boundary coordinate)
  MS2_P : linear modes 1..P-2 + K^-1 g, K^-1 f          (paper: M10S2 at P = 12)
  MF2_P : linear modes 1..P-2 + K^-1 g, g               (paper: M10F2)
  MF3_P : linear modes 1..P-3 + K^-1 g, g, K g          (paper: M9F3)
  U_P   : leading P columns of the two-stage union Ua (columns in sigma-hat order; U12a = Ua[:, :12]); rank 15, so P <= 15
Writes sweep_bases.npz and basis_check.csv in the working folder."""
import numpy as np, scipy.linalg as sl, json, csv, sys
from pathlib import Path
DATA = Path(sys.argv[1]); OUTD = Path(sys.argv[2])
n = 40; K = np.diag(np.full(n, 2.0176)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1); w2, V = np.linalg.eigh(K)
g = np.eye(n)[:, 28]; f = np.eye(n)[:, 20]; Kig = np.linalg.solve(K, g); Kif = np.linalg.solve(K, f)
keep = [i for i in range(n) if i != 28]; wp2, Vp = np.linalg.eigh(K[np.ix_(keep, keep)]); Pm = np.zeros((n, n - 1)); Pm[keep, :] = Vp
d = np.load(DATA / 'freedecay/rin_S5.npz'); X, Vel = d['disp'], d['vel']
Sx, Sv = X.T @ X / len(X), Vel.T @ Vel / len(Vel)
ev, Ue = np.linalg.eigh(Sx); o = np.argsort(ev)[::-1]; ev, Ue = ev[o], Ue[:, o]
kp = ev > 1e-10 * ev[0]; Ur = Ue[:, kp]; mu, chi = sl.eigh(Ur.T @ Sv @ Ur, Ur.T @ Sx @ Ur); Phi = Sx @ (Ur @ chi)
# union (build_ladder.py, unchanged logic)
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
B = {}
for P in range(9, 17):
    B[f'MT{P}'] = V[:, :P].copy()
    B[f'MD{P}'] = orth([V[:, :P - 1], Kig], P)
    B[f'POD{P}'] = Ue[:, :P].copy()
    B[f'SOD{P}'] = np.linalg.qr(Phi[:, :P])[0]
    B[f'CB{P}'] = svd_orth([Kig, Pm[:, :P - 1]], P)
    B[f'MS2_{P}'] = orth([V[:, :P - 2], Kig, Kif], P)
    B[f'MF2_{P}'] = orth([V[:, :P - 2], Kig, g], P)
    B[f'MF3_{P}'] = orth([V[:, :P - 3], Kig, g, K @ g], P)
    if P <= Ua.shape[1]: B[f'U{P}'] = Ua[:, :P].copy()
for k, Q in B.items(): assert np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=1e-10), k
np.savez(OUTD / 'sweep_bases.npz', **B)
# stored matrices of the same rule
st = {}
L = np.load(DATA / 'ladder_bases.npz'); S = np.load(DATA / 'study/bases.npz'); Vb = np.load(DATA / 'variant_bases.npz')
So = np.load(DATA / 'sod_comparator/sod_bases.npz'); A1 = np.load(DATA / 'apriori_comparator/apriori_bases.npz')
A2 = np.load(DATA / 'apriori_comparator/apriori_bases2.npz'); A3 = np.load(DATA / 'apriori_comparator/apriori_bases3.npz')
for P in (9, 10, 11, 12):
    for k in ('MT', 'MD', 'POD'): st[f'{k}{P}'] = ('ladder_bases.npz', f'{k}{P}', L[f'{k}{P}'])
    st[f'SOD{P}'] = ('sod_comparator/sod_bases.npz', f'SOD{P}', So[f'SOD{P}'])
for P in (10, 11, 12): st[f'U{P}'] = ('ladder_bases.npz', f'U{P}a', L[f'U{P}a'])
for k in ('MT', 'MD', 'POD'):
    st[f'{k}14'] = ('variant_bases.npz', f'{k}14', Vb[f'{k}14']); st[f'{k}15'] = ('study/bases.npz', f'{k}15', S[f'{k}15'])
st['SOD15'] = ('sod_comparator/sod_bases.npz', 'SOD15', So['SOD15'])
for P in (9, 10, 11):
    st[f'MF2_{P}'] = ('apriori_comparator/apriori_bases2.npz', f'KRa{P}', A2[f'KRa{P}']); st[f'MF3_{P}'] = ('apriori_comparator/apriori_bases2.npz', f'KRb{P}', A2[f'KRb{P}'])
st['MF2_12'] = ('apriori_comparator/apriori_bases.npz', 'KRY12a', A1['KRY12a']); st['MF3_12'] = ('apriori_comparator/apriori_bases.npz', 'KRY12b', A1['KRY12b'])
st['MS2_12'] = ('apriori_comparator/apriori_bases2.npz', 'MC12', A2['MC12']); st['CB12'] = ('apriori_comparator/apriori_bases3.npz', 'CB12', A3['CB12'])
rows = []
for u in B:
    r = dict(unit=u, P=B[u].shape[1], stored_file='', stored_key='', max_angle_deg='', max_abs_entry_diff='', res_Kinv_g=float(np.linalg.norm(Kig - B[u] @ (B[u].T @ Kig)) / np.linalg.norm(Kig)),
             res_g=float(np.linalg.norm(g - B[u] @ (B[u].T @ g))), res_Kg=float(np.linalg.norm(K @ g - B[u] @ (B[u].T @ (K @ g))) / np.linalg.norm(K @ g)), leverage_29=float(np.sum(B[u][28] ** 2)))
    if u in st:
        fn, key, Qs = st[u]; r.update(stored_file=fn, stored_key=key, max_angle_deg=float(np.degrees(sl.subspace_angles(B[u], Qs)).max()),
                                      max_abs_entry_diff=float(np.abs(B[u] - Qs).max()) if Qs.shape == B[u].shape else '')
    rows.append(r)
with open(OUTD / 'basis_check.csv', 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
print('n bases', len(B), 'union sigma_hat', np.array2string(sa / sa[0], precision=2))
for r in rows:
    if r['stored_file']: print(r['unit'], r['stored_key'], '%.2e' % r['max_angle_deg'], r['max_abs_entry_diff'] if r['max_abs_entry_diff'] == '' else '%.1e' % r['max_abs_entry_diff'])
