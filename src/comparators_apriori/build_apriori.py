"""A priori comparator bases at P = 12, built from the linear model and the location of the nonlinear spring only (no response data).
g = e_29 is the direction of the nonlinear force; K is the linear stiffness matrix (unit masses).
  KRY12a: linear modes 1-10, K^-1 g (static displacement under a load at the spring), g (unit displacement of the spring mass)
  KRY12b: linear modes 1-9,  K^-1 g, g, K g
  SHB12 : linear modes 1-10, e_21 (unit displacement of the forced mass), e_29: static-displacement Ritz vectors in the sense of
          AL-Shudeifat and Butcher, Nonlinear Dyn. 62 (2010) 821-840, here with linear modes."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import numpy as np, json, scipy.linalg as sl
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; L = np.load(PT.PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz')
n, kg = 40, 0.0176; K = (2 + kg) * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1); w2, V = np.linalg.eigh(K)
assert np.degrees(sl.subspace_angles(V[:, :12], L['MT12'])).max() < 1e-6, 'linear modes differ from the stored MT12'
g = np.zeros(n); g[28] = 1.0; e21 = np.zeros(n); e21[20] = 1.0; Kig = np.linalg.solve(K, g)
def orth(cols):
    Q, R = np.linalg.qr(np.column_stack(cols)); assert Q.shape[1] == 12 and np.abs(np.diag(R)).min() > 1e-8 * np.abs(np.diag(R)).max(); return Q
Bz = dict(KRY12a=orth([V[:, :10], Kig, g]), KRY12b=orth([V[:, :9], Kig, g, K @ g]), SHB12=orth([V[:, :10], e21, g]))
np.savez(PT.w(H / 'apriori_bases.npz'), **Bz)
res = lambda Q, v: float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))
info = {k: dict(angles_to_U12a_deg=np.degrees(sl.subspace_angles(Q, L['U12a']))[::-1].round(3).tolist(), angles_to_MD12_deg=np.degrees(sl.subspace_angles(Q, L['MD12']))[::-1].round(3).tolist(),
                res_Kinv_g=res(Q, Kig), res_g=res(Q, g)) for k, Q in Bz.items()}
info['reference'] = {k: dict(res_Kinv_g=res(np.linalg.qr(L[k])[0], Kig), res_g=res(np.linalg.qr(L[k])[0], g), res_Kg=res(np.linalg.qr(L[k])[0], K @ g)) for k in ('U12a', 'MT12', 'MD12', 'POD12')}
json.dump(info, open(PT.w(H / 'apriori_info.json'), 'w'), indent=1)
for k, v in info.items(): print(k, json.dumps(v)[:330])
