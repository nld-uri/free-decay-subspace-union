"""Self-contained S5 free-decay release, equivalent to the Study C helpers used by
second_release.py (s5_chain.build, sc_common.linear_modes / damped_rates,
sc_records.release_energy / record_spec / make_record) for the S5 chain only.

Release rule: impulsive velocity release from x_ref = 0, every in-band linear mode
(0-based 0, 2, 3, 4 = modes 1, 3, 4, 5) receives the kinetic energy E*, the largest linear
modal energy any in-band mode carries in any dense sample of the full-model scored census;
record length T = min(ln 1e3 / sigma_min, ln 1e6 / sigma_max) over in-band decay rates;
sampling dt = 2 pi / (40 omega_top).
"""
import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths as PT
sys.path.insert(0, str(PT.ENGINE_VENDOR))
import gatecore as gc

PARAMS = dict(N=40, kg=0.0176, k2=0.4, k3=1.0, j_nl=28, zeta=0.01, j_f=20)   # s5_config.json, scored sweep
INBAND = [0, 2, 3, 4]
CENSUS_FILE = PT.FREEDECAY / 'census_scored_amp.pkl'


def get_system(N=40, kg=0.0176, k2=0.4, k3=1.0, j_nl=28, zeta=0.01, j_f=20):
    K = np.zeros((N, N))
    for i in range(N):
        K[i, i] = 2.0 + kg
        if i > 0:
            K[i, i - 1] = K[i - 1, i] = -1.0
    w = np.sqrt(np.linalg.eigvalsh(K)); w1, w3 = w[0], w[2]
    alpha = 2 * zeta * w1 * w3 / (w1 + w3); beta = 2 * zeta / (w1 + w3)
    C = alpha * np.eye(N) + beta * K
    e = np.zeros(N); e[j_nl] = 1.0
    b = np.zeros(N); b[j_f] = 1.0
    s = gc.ForcedSystem(K, C, b, elements=[(e, k2, 2), (e, k3, 3)], name='S5_kg_chain_N%d' % N,
                        labels=['x%d' % (i + 1) for i in range(N)])
    s.omega = w; s.j_nl = j_nl
    return s


def linear_modes(sysm):
    """Undamped linear modes about x_ref; column sign: largest-magnitude entry positive."""
    Kt = sysm.K + sysm.jac_nl(sysm.x_ref); Kt = 0.5 * (Kt + Kt.T)
    w2, V = np.linalg.eigh(Kt)
    for j in range(V.shape[1]):
        k = np.argmax(np.abs(V[:, j]))
        if V[k, j] < 0:
            V[:, j] *= -1
    return np.sqrt(w2), V, Kt


def damped_rates(sysm, V, Kt):
    """Decay rate and damped frequency of each undamped mode's damped counterpart (MAC match)."""
    n = sysm.n
    Afs = np.block([[np.zeros((n, n)), np.eye(n)], [-Kt, -sysm.C]])
    lam, Wv = np.linalg.eig(Afs)
    keep = lam.imag > 0; lam, Wv = lam[keep], Wv[:n, keep]
    sig = np.zeros(n); wd = np.zeros(n)
    for i in range(n):
        mac = np.abs(V[:, i] @ Wv) ** 2 / np.sum(np.abs(Wv) ** 2, 0)
        j = int(np.argmax(mac)); sig[i] = -lam[j].real; wd[i] = lam[j].imag
    return sig, wd


def release_energy(sysm, w, V, census_file=CENSUS_FILE):
    n = sysm.n; Emax = np.zeros(n)
    cen = pickle.load(open(census_file, 'rb'))
    for r in cen['records']:
        if 'dense_states' not in r:
            continue
        D = np.asarray(r['dense_states'], float)
        q = (D[:, :n] - sysm.x_ref) @ V; qd = D[:, n:] @ V
        Emax = np.maximum(Emax, (0.5 * (qd ** 2 + (w ** 2) * q ** 2)).max(0))
    return float(Emax[INBAND].max()), Emax


def record_spec(sysm, w, V, sig):
    E_star, Emax = release_energy(sysm, w, V)
    s_ib = sig[INBAND]
    T = float(min(np.log(1e3) / s_ib.min(), np.log(1e6) / s_ib.max()))
    dt = float(2 * np.pi / (40 * w[INBAND].max()))
    return dict(name='S5', inband=INBAND, E_star=E_star, Emax=Emax, T=T, dt=dt,
                qd_in=np.sqrt(2 * E_star) * np.ones(len(INBAND)), omega=w, sigma=sig)


def make_record(sysm, spec, V, rtol=1e-11, atol=1e-13):
    ib = spec['inband']; x0 = sysm.x_ref.copy()
    z0 = np.concatenate([x0, V[:, ib] @ spec['qd_in']])
    t = np.arange(0.0, spec['T'] + 0.5 * spec['dt'], spec['dt'])
    Y, info = gc.integrate(sysm, z0, 0.0, t, 0.0, 1.0, rtol=rtol, atol=atol, blow=1e8)
    if info['status'] != 0:
        raise RuntimeError('integration status %d' % info['status'])
    n = sysm.n
    disp = Y[:, :n].copy() - sysm.x_ref; vel = Y[:, n:].copy()
    acc = np.array([sysm.rhs(0.0, y, 0.0, 1.0)[n:] for y in Y])
    q = disp @ V; qd = vel @ V
    Emode = 0.5 * (qd ** 2 + (spec['omega'] ** 2) * q ** 2)
    return dict(t=t, disp=disp, vel=vel, acc=acc, x0=x0, Emode=Emode, nfev=info['nfev'])
