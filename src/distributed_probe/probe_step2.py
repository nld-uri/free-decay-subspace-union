"""Step 2 of the bounded probe: one free decay of the distributed variant, windowed CVD families, union basis, and the
equal-size comparison bases. Same rules as for the S5 chain: impulsive release of linear modes 1, 3, 4, 5 with equal kinetic
energy E* (largest in-band linear modal energy in the full-model census dense samples; here the REST history only), record
length and sampling by the S5 rule, 16 equal windows, family SVD tolerance 1e-3, union SVD absolute tolerance 1e-6.
usage: probe_step2.py VARIANT"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import os, sys, json, pickle, numpy as np, scipy.linalg as sl
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import dist_systems as DS
E = DS.E; H = DS.H; AR = PT.SRC
sys.path.insert(0, str(AR)); sys.path.insert(0, str(AR / 'identification')); PT.import_ncvd()
import s5_release as scr, sm_basis as sm
variant = sys.argv[1]; full = DS.system(variant); n = 40; INB = scr.INBAND
w, V, Kt = scr.linear_modes(full); sig, wd = scr.damped_rates(full, V, Kt); assert np.allclose(Kt, full.K)
Emax = np.zeros(n)
for p in sorted((H / 'census' / variant / 'FULL').glob('rest_*.pkl')):
    r = pickle.load(open(p, 'rb'))['record']
    if 'dense_states' in r:
        D = np.asarray(r['dense_states'], float); q = D[:, :n] @ V; qd = D[:, n:] @ V; Emax = np.maximum(Emax, (0.5 * (qd ** 2 + w ** 2 * q ** 2)).max(0))
E_star = float(Emax[INB].max()); s_ib = sig[INB]
spec = dict(name=variant, inband=INB, E_star=E_star, T=float(min(np.log(1e3) / s_ib.min(), np.log(1e6) / s_ib.max())), dt=float(2 * np.pi / (40 * w[INB].max())), qd_in=np.sqrt(2 * E_star) * np.ones(4), omega=w, sigma=sig)
scale = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1     # S5 accepted record used s = 0.1 of E*
spec['qd_in'] = spec['qd_in'] * np.sqrt(scale)
rec = scr.make_record(full, spec, V); np.savez_compressed(PT.w(H / f'decay_{variant}.npz'), **{k: rec[k] for k in ('t', 'disp', 'vel', 'acc', 'Emode')}, V=V, omega=w)
order = sm.reference_order(w, INB); idn = sm.identify(rec['disp'], rec['vel'], rec['acc'], V[:, order], list(range(4)), n_windows=16)
F = []; fam = []
for m in range(4):
    U, sv, r = sm.robustness_svd(idn['masters'][m]['S3']); F.append(U[:, :r]); fam.append(int(r))
Ua, s, _ = np.linalg.svd(np.hstack(F), full_matrices=False); Pnat = int((s > 1e-6).sum())
B = {'UN12': Ua[:, :12], 'MT12': V[:, :12]}
# static modal derivatives of the quadratic terms: theta_ik = K^-1 sum_e 2 k2 (g_e.phi_i)(g_e.phi_k) g_e, modes 1..5 (15 pairs)
G = np.array(DS.directions(variant)).T; Th = []
for i in range(5):
    for k in range(i, 5): Th.append(np.linalg.solve(full.K, G @ (0.8 * (G.T @ V[:, i]) * (G.T @ V[:, k]))))
Th = np.array(Th).T; Th = Th / np.linalg.norm(Th, axis=0)
for m in (9, 6):
    R = Th - V[:, :m] @ (V[:, :m].T @ Th); Ur, sr, _ = np.linalg.svd(R, full_matrices=False); B[f'MD12m{m}'] = np.linalg.qr(np.hstack([V[:, :m], Ur[:, :12 - m]]))[0]
Up, sp, _ = np.linalg.svd(rec['disp'].T, full_matrices=False); B['POD12'] = Up[:, :12]
for k, Q in B.items(): assert Q.shape == (40, 12) and np.allclose(Q.T @ Q, np.eye(12), atol=1e-9), k
np.savez(PT.w(H / f'bases_{variant}.npz'), **B)
lev = lambda Q: np.sum(Q ** 2, axis=1)
info = dict(variant=variant, E_star=E_star, scale=scale, T=spec['T'], dt=spec['dt'], n_samples=int(len(rec['t'])), state_rank=int(idn['rank']), family_ranks=fam, union_sv=[float(f'{x:.3g}') for x in s[:20]], P_natural=Pnat,
            peak_disp=float(np.abs(rec['disp']).max()), peak_ext=float(np.abs(rec['disp'] @ G).max()),
            angles_deg={k: [float(f'{a:.3g}') for a in np.degrees(sl.subspace_angles(B['UN12'], Q))[:4]] for k, Q in B.items() if k != 'UN12'},
            MD_resid_outside={k: [float(f'{np.linalg.norm(Th[:, c] - Q @ (Q.T @ Th[:, c])):.3g}') for c in range(Th.shape[1])] for k, Q in B.items()},
            leverage_max={k: [int(np.argmax(lev(Q))) + 1, float(lev(Q).max()), float(np.median(lev(Q)))] for k, Q in B.items()})
json.dump(info, open(PT.w(H / f'bases_{variant}_info.json'), 'w'), indent=1); print(json.dumps(info, indent=0)[:2500])
