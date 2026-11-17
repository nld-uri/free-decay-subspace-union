"""Comparator bases built from the chain pinned at the spring mass (the large-amplitude limit of a stiffening grounded spring).
  CB12 : Craig-Bampton basis with the spring mass as the only boundary coordinate: constraint mode K^-1 g (static shape) + fixed-interface
         (pinned-chain) modes 1-11.
  LP12 : linear modes 1-6 + pinned-chain modes 1-6 (the modes of the two limiting linear systems below about the same frequency).
A pinned mode of frequency w_p equals (K - w_p^2 I)^-1 g up to scale: the response to a harmonic force of direction g at w_p."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import json, numpy as np, scipy.linalg as sl
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; PB = PT.PB
N = 40; K = np.diag(np.full(N, 2.0176)) - np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1); w2, V = np.linalg.eigh(K); g = np.eye(N)[:, 28]
keep = [i for i in range(N) if i != 28]; wp2, Vp = np.linalg.eigh(K[np.ix_(keep, keep)]); P = np.zeros((N, N - 1)); P[keep, :] = Vp
for k in range(8):
    r = np.linalg.solve(K - wp2[k] * np.eye(N), g); r /= np.linalg.norm(r); assert min(np.linalg.norm(r - P[:, k]), np.linalg.norm(r + P[:, k])) < 1e-6
psi = np.linalg.solve(K, g)
raw = {'CB12': np.column_stack([psi, P[:, :11]]), 'LP12': np.column_stack([V[:, :6], P[:, :6]])}
B = {}; info = {'pinned_freqs': [float(x) for x in np.sqrt(wp2[:12])], 'linear_freqs': [float(x) for x in np.sqrt(w2[:12])]}
L = dict(np.load(PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz')); A = np.load(H / 'apriori_bases.npz')
res = lambda v, Q: float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))
for k, R in raw.items():
    Uq, s, _ = np.linalg.svd(R / np.linalg.norm(R, axis=0), full_matrices=False); Q = Uq; B[k] = Q; assert s[-1] > 1e-9 and np.allclose(Q.T @ Q, np.eye(12), atol=1e-12), (k, s[-1])   # LP12 is nearly rank deficient (5.7e-8): its weakest direction is the high-mode tail that separates pinned from linear modes
    info[k] = dict(smallest_sv=float(s[-1]), resid={'K^-1 g': res(psi, Q), 'g': res(g, Q), 'K g': res(K @ g, Q)}, leverage_29=float(np.sum(Q[28] ** 2)),
                   angles_to_U12a=[float(a) for a in np.sort(np.degrees(sl.subspace_angles(Q, L['U12a'])))[-4:]], angles_to_M9F3=[float(a) for a in np.sort(np.degrees(sl.subspace_angles(Q, A['KRY12b'])))[-4:]])
info['pinned_modes_outside'] = {nm: [res(P[:, k], Q) for k in range(11)] for nm, Q in (('U12a', L['U12a']), ('MD12', L['MD12']), ('MT12', L['MT12']), ('POD12', L['POD12']), ('M9F3', A['KRY12b']), ('M10F2', A['KRY12a']))}
info['linear_modes_outside_U12a'] = [res(V[:, k], L['U12a']) for k in range(14)]
np.savez(PT.w(H / 'apriori_bases3.npz'), **B); json.dump(info, open(PT.w(H / 'apriori_info3.json'), 'w'), indent=1)
for k in B: print(k, {a: (round(b, 4) if isinstance(b, float) else {x: round(y, 4) for x, y in b.items()} if isinstance(b, dict) else [round(x, 2) for x in b]) for a, b in info[k].items()})
print('pinned modes 1-11 outside U12a:', [round(x, 3) for x in info['pinned_modes_outside']['U12a']])
print('linear modes 1-14 outside U12a:', [round(x, 3) for x in info['linear_modes_outside_U12a']])
