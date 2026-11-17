"""Check of the remark in Sect. 3: a mode of the chain with a linear spring of any stiffness kappa at mass 29 equals
(K - w^2 I)^-1 g up to scale, with w^2 between the free-chain and the pinned-chain value of the same mode number."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import numpy as np
N = 40; K = np.diag(np.full(N, 2.0176)) - np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1); g = np.eye(N)[:, 28]; w2 = np.linalg.eigvalsh(K)
keep = [i for i in range(N) if i != 28]; wp2 = np.linalg.eigvalsh(K[np.ix_(keep, keep)]); worst = 0.0
for kap in (0.01, 0.1, 1.0, 10.0, 1e3):
    lam, V = np.linalg.eigh(K + kap * np.outer(g, g))
    for k in range(6):
        assert abs(V[28, k]) > 1e-9 and w2[k] - 1e-12 <= lam[k] <= wp2[k] + 1e-12, (kap, k)
        r = np.linalg.solve(K - lam[k] * np.eye(N), g); r /= np.linalg.norm(r); worst = max(worst, min(np.linalg.norm(r - V[:, k]), np.linalg.norm(r + V[:, k])))
assert worst < 1e-9; print(f'modes 1-6, kappa = 0.01 .. 1000: largest mismatch {worst:.1e}; frequencies interlace the free and pinned values')
