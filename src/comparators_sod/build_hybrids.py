"""Dimension-preserving replacement bases between U12a and MD12.
Principal vectors (u_i, m_i) of the two subspaces: ten pairs agree within 0.63 deg, two differ (40.6 and 84.5 deg).
MDu40: MD12 with its 40.6-deg direction replaced by U12a's;  MDu84: MD12 with its 84.5-deg direction replaced.
Um40 : U12a with its 40.6-deg direction replaced by MD12's;  Um84 : U12a with its 84.5-deg direction replaced.
(MDu84 and Um40 differ only in the ten shared directions; likewise MDu40 and Um84.)"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import numpy as np, json, scipy.linalg as sl
from pathlib import Path
H = PT.PB / 'sod_comparator_2026-11-15'; L = np.load(PT.PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz')
A, B = L['U12a'], L['MD12']; Uu, s, Vt = np.linalg.svd(A.T @ B); pu, pm = A @ Uu, B @ Vt.T
pa = np.degrees(np.arccos(np.clip(s, -1, 1))); assert (pa[:10] < 1).all() and pa[10] > 30 and pa[11] > 80
i40, i84 = 10, 11
def orth(cols): Q, _ = np.linalg.qr(np.column_stack(cols)); assert np.allclose(Q.T @ Q, np.eye(12), atol=1e-12); return Q
Hy = dict(MDu40=orth([pm[:, :10], pu[:, i40], pm[:, i84]]), MDu84=orth([pm[:, :10], pm[:, i40], pu[:, i84]]),
          Um40=orth([pu[:, :10], pm[:, i40], pu[:, i84]]), Um84=orth([pu[:, :10], pu[:, i40], pm[:, i84]]))
np.savez(PT.w(H / 'hybrid_bases.npz'), **Hy, pu=pu, pm=pm, angles=pa)
ang = lambda X, Y: float(np.degrees(sl.subspace_angles(X, Y)).max())
info = dict(principal_angles=pa.tolist(), consistency={'MDu84_vs_Um40': ang(Hy['MDu84'], Hy['Um40']), 'MDu40_vs_Um84': ang(Hy['MDu40'], Hy['Um84'])},
            to_U12a={k: ang(v, A) for k, v in Hy.items()}, to_MD12={k: ang(v, B) for k, v in Hy.items()})
json.dump(info, open(PT.w(H / 'hybrid_info.json'), 'w'), indent=1); print(json.dumps(info, indent=1)[:900])
