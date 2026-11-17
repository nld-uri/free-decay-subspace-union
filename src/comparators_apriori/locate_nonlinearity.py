"""Does the decay-built basis locate the nonlinear spring without being told where it is?
(1) Leverage of each mass: squared norm of the projection of the unit vector e_j onto the basis (diagonal of the projector).
(2) The same after removing the leading linear modes from the basis (what the decay adds beyond them).
(3) Recovery of the three explicit vectors K^-1 g, g, K g from the union basis: residual outside the basis, for the true g = e_29
    and, as a control, for every other mass j (g_j = e_j)."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import numpy as np, json
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; PB = PT.PB
L = np.load(PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz'); S = np.load(PB / 'sod_comparator_2026-11-15/sod_bases.npz')
n, kg = 40, 0.0176; K = (2 + kg) * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1); w2, V = np.linalg.eigh(K)
B = {k: np.linalg.qr(L[k])[0] for k in ('U12a', 'U11a', 'U10a', 'U9b', 'MT12', 'MD12', 'POD12')}; B['SOD12'] = np.linalg.qr(S['SOD12'])[0]
out = {}
print('(1) leverage of each mass, top five (mass: value); a basis with no preferred location would give 12/40 = 0.30 everywhere')
for k, Q in B.items():
    lev = (Q ** 2).sum(1); top = np.argsort(-lev)[:5]; out[k] = dict(leverage=lev.tolist())
    print(f"  {k:6s} max at mass {top[0] + 1:2d} = {lev[top[0]]:.3f}; next: " + ', '.join(f'{j + 1}: {lev[j]:.3f}' for j in top[1:]) + f"; median {np.median(lev):.3f}")
print('\n(2) leverage after removing linear modes 1..m from U12a (what the decay adds), top three')
for m in (8, 9, 10):
    Vm = V[:, :m]; R = B['U12a'] - Vm @ (Vm.T @ B['U12a']); Ur, s, _ = np.linalg.svd(R, full_matrices=False); r = int((s > 1e-6).sum()); Qr = Ur[:, :r]
    lev = (Qr ** 2).sum(1); top = np.argsort(-lev)[:3]
    print(f"  modes 1-{m} removed: {r} directions remain (singular values {np.round(s[:r], 3)}); leverage max at mass {top[0] + 1} = {lev[top[0]]:.3f}; next " + ', '.join(f'{j + 1}: {lev[j]:.3f}' for j in top[1:]))
    out[f'U12a_minus_modes{m}'] = dict(rank=r, leverage=lev.tolist())
print('\n(3) residual of K^-1 e_j, e_j, K e_j outside U12a for the true location (29) and the best three other locations by e_j residual')
res = lambda Q, v: float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v)); Q = B['U12a']; rows = []
for j in range(n):
    e = np.zeros(n); e[j] = 1; rows.append((j + 1, res(Q, np.linalg.solve(K, e)), res(Q, e), res(Q, K @ e)))
rows.sort(key=lambda r: r[2])
for r in rows[:4]: print(f"  mass {r[0]:2d}: K^-1 e_j {r[1]:.2e}   e_j {r[2]:.3f}   K e_j {r[3]:.3f}")
print('  median over all masses: K^-1 e_j %.3f, e_j %.3f, K e_j %.3f' % tuple(np.median(np.array(rows)[:, i]) for i in (1, 2, 3)))
out['recovery_by_mass'] = rows; json.dump(out, open(PT.w(H / 'locate_nonlinearity.json'), 'w'), indent=1)
