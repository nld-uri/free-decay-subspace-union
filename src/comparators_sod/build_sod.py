"""Global (configuration) SOD of the accepted free decay, as defined in the companion SOD paper:
second moments about zero, pencil Sigma_v psi = mu Sigma_x psi solved in the POD subspace whose eigenvalues
exceed 1e-10 of the largest, smooth modes phi = Sigma_x psi ordered by ascending mu (plain SOD order, R0).
Writes sod_bases.npz (orthonormal bases of the r smoothest modes, r = 9..12 and 15) and sod_info.json."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import numpy as np, json, scipy.linalg as sl
from pathlib import Path
H = PT.PB / 'sod_comparator_2026-11-15'; PB = PT.PB
d = np.load(PT.FREEDECAY / 'rin_S5.npz'); X, V = d['disp'], d['vel']
L = np.load(PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz')
Sx, Sv = X.T @ X / len(X), V.T @ V / len(V)
w, U = np.linalg.eigh(Sx); o = np.argsort(w)[::-1]; w, U = w[o], U[:, o]
assert np.degrees(sl.subspace_angles(U[:, :12], L['POD12'])).max() < 1e-6      # same decay, same POD
keep = w > 1e-10 * w[0]; Ur = U[:, keep]; rank = int(keep.sum())
mu, chi = sl.eigh(Ur.T @ Sv @ Ur, Ur.T @ Sx @ Ur)                               # ascending mu
Phi = Sx @ (Ur @ chi)                                                            # smooth modes
out = {}
for r in (9, 10, 11, 12, 15):
    Q, _ = np.linalg.qr(Phi[:, :r]); out[f'SOD{r}'] = Q
np.savez(PT.w(H / 'sod_bases.npz'), **out, smooth_modes=Phi, mu=mu)
K = np.diag(np.full(40, 2.0176)) - np.diag(np.ones(39), 1) - np.diag(np.ones(39), -1)
g = np.zeros(40); g[28] = 1; th = np.linalg.solve(K, g); th /= np.linalg.norm(th)
res = lambda Q: float(np.linalg.norm(th - Q @ (Q.T @ th)))
ang = lambda A, B: np.sort(np.degrees(sl.subspace_angles(A, B)))
info = dict(data_rank=rank, sod_freq=np.sqrt(mu[:15]).tolist(), linear_freq=np.sort(d['omega'])[:15].tolist(),
            theta_residual={k: res(Q) for k, Q in list(out.items()) + [(u, L[u]) for u in ('U12a', 'MT12', 'MD12', 'POD12')]},
            angles_SOD12={u: ang(out['SOD12'], L[u]).tolist() for u in ('U12a', 'MT12', 'MD12', 'POD12')},
            nest={f'SOD{r}_in_U12a': float(ang(out[f'SOD{r}'], L['U12a']).max()) for r in (9, 10, 11)},
            ladder_angles={f'SOD{r}_vs_U{r}': ang(out[f'SOD{r}'], L[n]).tolist() for r, n in ((9, 'U9b'), (10, 'U10a'), (11, 'U11a'))})
json.dump(info, open(PT.w(H / 'sod_info.json'), 'w'), indent=1)
print('data rank', rank); print('SOD freq', np.round(info['sod_freq'], 4)); print('lin freq', np.round(info['linear_freq'], 4))
print('theta residual', {k: f'{v:.2e}' for k, v in info['theta_residual'].items()})
for u, a in info['angles_SOD12'].items(): print('SOD12 vs', u, ': n<1deg', int((np.array(a) < 1).sum()), 'largest', np.round(a[-4:], 2))
print('nest', {k: round(v, 3) for k, v in info['nest'].items()})
for k, a in info['ladder_angles'].items(): print(k, 'largest', np.round(a[-3:], 2))
# hybrid design: principal vectors of U12a vs MD12
A, B = L['U12a'], L['MD12']; Uu, s, Vt = np.linalg.svd(A.T @ B); pa = np.degrees(np.arccos(np.clip(s, -1, 1)))
print('U12a vs MD12 principal angles', np.round(pa, 3))
pu = A @ Uu; print('weights of differing U12a principal vectors on union columns 1..12 (sigma order):')
for i in (10, 11): print('  angle %.1f deg:' % pa[i], np.round((A.T @ pu[:, i])**2, 3))
