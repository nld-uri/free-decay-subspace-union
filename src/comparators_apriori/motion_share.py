"""How much of the motion do the three explicit vectors carry beyond the nine linear modes they are added to?
Share = squared norm of the displacement samples in the part of span{K^-1 g, g, K g} orthogonal to linear modes 1-9, divided by the total squared norm.
Computed for the free decay used for identification and for the full model's stored strobe samples (rest history) at large forcing amplitudes."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import numpy as np, pickle, json
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; PB = PT.PB
n, kg = 40, 0.0176; K = (2 + kg) * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1); w2, V = np.linalg.eigh(K); g = np.zeros(n); g[28] = 1
V9 = V[:, :9]; A = np.column_stack([np.linalg.solve(K, g), g, K @ g]); A = A - V9 @ (V9.T @ A); Qa = np.linalg.qr(A)[0]      # the three vectors, modes 1-9 removed
def shares(X):
    tot = (X ** 2).sum(); return dict(in_modes_1_9=float(((X @ V9) ** 2).sum() / tot), in_three_vectors_beyond_modes=float(((X @ Qa) ** 2).sum() / tot), each=[float(((X @ Qa[:, i]) ** 2).sum() / tot) for i in range(3)], rest=float(1 - (((X @ V9) ** 2).sum() + ((X @ Qa) ** 2).sum()) / tot))
D = np.load(PT.FREEDECAY / 'rin_S5.npz'); out = {'decay': shares(D['disp'])}
print('free decay            :', {k: (f'{v:.2e}' if not isinstance(v, list) else [f'{x:.1e}' for x in v]) for k, v in out['decay'].items()})
G = json.load(open(PB / 'bundle_svd_check_2026-11-12/shadow_study/protocol.json'))['grid']
for j in (30, 38, 43, 44, 46, 50):
    R = pickle.load(open(PB / f'bundle_svd_check_2026-11-12/shadow_study/results/census/FULL/rest_{j:02d}.pkl', 'rb'))['record']; S = np.asarray(R['strobe_states'], float)[:, :n]
    s = shares(S); out[f'full_A{G[j]:.0f}'] = dict(type=R['type'], **s)
    print(f"full model A = {G[j]:7.1f} ({R['type']:3s}):", {k: (f'{v:.2e}' if not isinstance(v, list) else [f'{x:.1e}' for x in v]) for k, v in s.items()})
json.dump(out, open(PT.w(H / 'motion_share.json'), 'w'), indent=1)
