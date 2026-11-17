"""Follow-up a priori bases (linear model and spring location only; g = e_29, K linear stiffness, f = e_21 forcing location).
Ladder, rest history:  KRa{P} = linear modes 1..P-2 + {K^-1 g, g};   KRb{P} = linear modes 1..P-3 + {K^-1 g, g, K g};   P = 9, 10, 11 (P = 12 exist as KRY12a, KRY12b).
Five histories:        MC12   = linear modes 1-10 + {K^-1 g, K^-1 f}  (static corrections for the local element and the forcing input, Milman and Chu);
                       KRY12c = linear modes 1-8 + {K^-1 g, g, K g, K^2 g};   KRY12d = linear modes 1-9 + {g, K g, K^2 g} (no static vector)."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import numpy as np, json, scipy.linalg as sl
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; L = np.load(PT.PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz')
n, kg = 40, 0.0176; K = (2 + kg) * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1); w2, V = np.linalg.eigh(K)
g = np.zeros(n); g[28] = 1.0; f = np.zeros(n); f[20] = 1.0; Kig, Kif = np.linalg.solve(K, g), np.linalg.solve(K, f)
def orth(cols, P):
    Q, R = np.linalg.qr(np.column_stack(cols)); assert Q.shape[1] == P and np.abs(np.diag(R)).min() > 1e-8 * np.abs(np.diag(R)).max(); return Q
B = {}
for P in (9, 10, 11): B[f'KRa{P}'] = orth([V[:, :P - 2], Kig, g], P); B[f'KRb{P}'] = orth([V[:, :P - 3], Kig, g, K @ g], P)
B['MC12'] = orth([V[:, :10], Kig, Kif], 12); B['KRY12c'] = orth([V[:, :8], Kig, g, K @ g, K @ K @ g], 12); B['KRY12d'] = orth([V[:, :9], g, K @ g, K @ K @ g], 12)
np.savez(PT.w(H / 'apriori_bases2.npz'), **B)
info = {k: dict(dim=Q.shape[1], angles_to_U12a_deg=np.degrees(sl.subspace_angles(Q, L['U12a']))[::-1].round(2).tolist()[-3:]) for k, Q in B.items() if Q.shape[1] == 12}
json.dump(info, open(PT.w(H / 'apriori_info2.json'), 'w'), indent=1); print(json.dumps(info))
