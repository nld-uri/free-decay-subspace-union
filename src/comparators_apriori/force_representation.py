"""How much of the nonlinear-force direction g = e_29 each basis holds (leverage ||Q^T g||^2) against its census outcome.
Five-history units: spurious aperiodic of 85, tau, real aperiodic reproduced of 12. All bases P = 12 unless the name says otherwise."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import json, numpy as np
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; PB = PT.PB
N = 40; K = np.diag(np.full(N, 2.0176)) - np.diag(np.ones(N - 1), 1) - np.diag(np.ones(N - 1), -1); g = np.eye(N)[:, 28]
B = {}
for f in ('bundle_svd_check_2026-11-12/ladder_bases.npz', 'sod_comparator_2026-11-15/sod_bases.npz', 'sod_comparator_2026-11-15/hybrid_bases.npz', 'apriori_comparator_2026-11-16/apriori_bases.npz', 'apriori_comparator_2026-11-16/apriori_bases2.npz', 'apriori_comparator_2026-11-16/apriori_bases3.npz'):
    for k, v in np.load(PB / f).items(): B.setdefault(k, v)
S = json.load(open(H / 'apriori_scores.json')); O = json.load(open(PB / 'sod_comparator_2026-11-15/new_unit_scores.json'))
res = lambda v, Q: float(np.linalg.norm(v - Q @ (Q.T @ v)) / np.linalg.norm(v))
rows = []
for u in sorted(set(S) | set(O)):
    sc = S.get(u) or O[u]
    if u not in B or not isinstance(sc, dict) or 'all' not in sc: continue
    a = sc['all']; Q = B[u]
    fa = [r for r in sc['rows'] if r['score'] is not None and r['full'] in ('CH', 'QP')]
    rows.append(dict(unit=u, P=int(Q.shape[1]), leverage_g=float(np.sum((Q.T @ g) ** 2)), res_Kinv_g=res(np.linalg.solve(K, g), Q), res_Kg=res(K @ g, Q), tau=a['tau'], tau_A50=a['tau_A50'], spurious=a['aper'], n_fullP=a['n_fullP_A50'], real_rep=sum(r['score'] == 1 for r in fa), n_real=len(fa)))
rows.sort(key=lambda r: -r['leverage_g'])
x = np.array([r['leverage_g'] for r in rows]); y = np.array([r['spurious'] for r in rows])
from scipy.stats import spearmanr
rho = spearmanr(x, y).statistic
json.dump(dict(rows=rows, spearman_leverage_vs_spurious=float(rho), n=len(rows)), open(PT.w(H / 'force_representation.json'), 'w'), indent=1)
print(f"{'unit':8s} {'P':>2s} {'lev(g)':>7s} {'res K^-1g':>9s} {'res Kg':>7s} {'spur':>5s} {'tau':>6s} {'tauA50':>6s} {'real':>5s}")
for r in rows: print(f"{r['unit']:8s} {r['P']:2d} {r['leverage_g']:7.3f} {r['res_Kinv_g']:9.2g} {r['res_Kg']:7.3f} {r['spurious']:3d}/{r['n_fullP']} {r['tau']:6.3f} {r['tau_A50']:6.3f} {r['real_rep']:2d}/{r['n_real']}")
print('Spearman rank correlation, leverage vs spurious count: %.2f over %d bases' % (rho, len(rows)))
