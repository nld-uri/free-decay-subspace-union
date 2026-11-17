"""Check of the identity stated in Sect. 3: on a chain of unit masses and unit springs with a coupling spring between
masses 15 and 16 (the system of Kumar and Burton, DETC2009-87416), the K-B load b = (-1, -2, 2, 1) at masses 14-17 equals
5 g - K g with g = e_16 - e_15, so the K-B vector K^-1 b equals 5 K^-1 g - g and the pair (Milman-Chu vector K^-1 g,
K-B vector) spans K^-1 g and g. Derivation: K g = (e_14 - 3 e_15 + 3 e_16 - e_17) for interior unit springs, hence
5 g - K g = -e_14 - 2 e_15 + 2 e_16 + e_17 = b. The identity uses only rows 14-17 of K, so it holds for either end condition."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import numpy as np
n = 20
for right in ('free', 'fixed'):
    K = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    if right == 'free': K[-1, -1] = 1.0
    g = np.zeros(n); g[15] = 1.0; g[14] = -1.0                     # e_16 - e_15 (1-based mass numbers)
    b = np.zeros(n); b[13:17] = [-1, -2, 2, 1]                     # Kumar-Burton load, masses 14-17
    assert np.array_equal(5 * g - K @ g, b)
    kb = np.linalg.solve(K, b); mc = np.linalg.solve(K, g)
    assert np.allclose(kb, 5 * mc - g, atol=1e-12)
    Q = np.linalg.qr(np.column_stack([mc, kb]))[0]
    assert np.linalg.norm(g - Q @ (Q.T @ g)) < 1e-12              # the pair spans g as well as K^-1 g
    print(f'right end {right}: K-B vector = 5 K^-1 g - g holds; K-B displacement at masses 13-18: {np.round(kb[12:18], 6)}')
print('identity verified')
