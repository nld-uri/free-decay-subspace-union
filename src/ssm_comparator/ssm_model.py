"""SSM reduced model exported by build_ssm.m (SSMTool 2.6), made to look like gatecore.ForcedSystem so the frozen
classifier (gatecore.settle_and_classify, lyapunov_max, shoot; transient_numeric.check_record) runs unchanged on it.
State vector: y = [Re q_1..Re q_M, Im q_1..Im q_M], q_j the complex coordinate of master mode j; SSMTool's
parametrization vector is p = (q_1, q_1*, ..., q_M, q_M*). Reduced dynamics p' = R0(p) + A sum_k R1_k exp(i kappa_k Om t);
physical state z = [x; v] = Re W0(p) + A Re sum_k W1_k exp(i kappa_k Om t) (same evaluation as reduced_to_full_traj.m).
The Jacobian acts through the exact directional derivative of the monomials (tangent columns, as in gatecore._deriv).
The integrator is gatecore._integrate (same tableau, controller, tolerances, blow-up limit 1e6) with this right-hand side."""
import numpy as np
from numba import njit
from scipy.io import loadmat

def _tree(exps):
    """Monomials as parent*variable; returns parent, var, index-of-requested."""
    idx = {}; par = []; var = []
    def add(e):
        if e in idx: return idx[e]
        k = next(i for i, x in enumerate(e) if x); q = list(e); q[k] -= 1
        p = -1 if sum(q) == 0 else add(tuple(q))
        idx[e] = len(par); par.append(p); var.append(k); return idx[e]
    pos = [add(tuple(int(v) for v in e)) for e in exps]
    return np.array(par, np.int64), np.array(var, np.int64), np.array(pos, np.int64)

@njit(cache=True)
def _rhs(t, z, ntan, M, A, Om, par, var, CR, CI, F, kap, out):
    # CR, CI: (nmono, M) real and imaginary parts of the q-rows of R0; F: (M, nk) forcing coefficients
    nm = par.size; m = np.empty(nm, np.complex128); v = np.empty(2 * M, np.complex128)
    for j in range(M):
        v[2 * j] = z[j] + 1j * z[M + j]; v[2 * j + 1] = z[j] - 1j * z[M + j]
    for i in range(nm):
        m[i] = v[var[i]] if par[i] < 0 else m[par[i]] * v[var[i]]
    for i in range(2 * M): out[i] = 0.0
    for i in range(nm):
        a = m[i].real; b = m[i].imag
        for j in range(M):
            out[j] += CR[i, j] * a - CI[i, j] * b; out[M + j] += CR[i, j] * b + CI[i, j] * a
    for k in range(kap.size):
        c = np.cos(kap[k] * Om * t); s = np.sin(kap[k] * Om * t)
        for j in range(M):
            out[j] += A * (F[j, k].real * c - F[j, k].imag * s); out[M + j] += A * (F[j, k].real * s + F[j, k].imag * c)
    if ntan > 0:
        dv = np.empty(2 * M, np.complex128); dm = np.empty(nm, np.complex128)
        for c_ in range(ntan):
            off = 2 * M * (1 + c_)
            for j in range(M):
                dv[2 * j] = z[off + j] + 1j * z[off + M + j]; dv[2 * j + 1] = z[off + j] - 1j * z[off + M + j]
            for i in range(nm):
                dm[i] = dv[var[i]] if par[i] < 0 else dm[par[i]] * v[var[i]] + m[par[i]] * dv[var[i]]
            for i in range(2 * M): out[off + i] = 0.0
            for i in range(nm):
                a = dm[i].real; b = dm[i].imag
                for j in range(M):
                    out[off + j] += CR[i, j] * a - CI[i, j] * b; out[off + M + j] += CR[i, j] * b + CI[i, j] * a

@njit(cache=True)
def _integ(z0, t0, tout, rtol, atol, ntan, M, A, Om, par, var, CR, CI, F, kap, AA, BB, CC, E3, E5, h0, max_steps, blow):
    # line-for-line gatecore._integrate with _deriv replaced by _rhs; also returns the time reached
    N = z0.size; Y = np.empty((tout.size, N)); y = z0.copy(); t = t0; KK = np.empty((13, N)); fy = np.empty(N)
    _rhs(t, y, ntan, M, A, Om, par, var, CR, CI, F, kap, fy)
    h = h0; nfev = 1; nstep = 0; rej = False; status = 0; tmp = np.empty(N); yn = np.empty(N); fn = np.empty(N)
    for jj in range(tout.size):
        T = tout[jj]
        while t < T - 1e-13 * max(1.0, abs(T)):
            hh = min(h, T - t); last = hh < h
            while True:
                for i in range(N): KK[0, i] = fy[i]
                for s in range(1, 12):
                    for i in range(N):
                        acc = 0.0
                        for r in range(s): acc += AA[s, r] * KK[r, i]
                        tmp[i] = y[i] + hh * acc
                    _rhs(t + CC[s] * hh, tmp, ntan, M, A, Om, par, var, CR, CI, F, kap, KK[s])
                for i in range(N):
                    acc = 0.0
                    for r in range(12): acc += BB[r] * KK[r, i]
                    yn[i] = y[i] + hh * acc
                _rhs(t + hh, yn, ntan, M, A, Om, par, var, CR, CI, F, kap, fn)
                for i in range(N): KK[12, i] = fn[i]
                nfev += 12; n5 = 0.0; n3 = 0.0
                for i in range(N):
                    sc = atol + max(abs(y[i]), abs(yn[i])) * rtol; e5 = 0.0; e3 = 0.0
                    for r in range(13): e5 += E5[r] * KK[r, i]; e3 += E3[r] * KK[r, i]
                    e5 /= sc; e3 /= sc; n5 += e5 * e5; n3 += e3 * e3
                err = 0.0 if (n5 == 0.0 and n3 == 0.0) else hh * n5 / np.sqrt((n5 + 0.01 * n3) * N)
                if err < 1.0:
                    fac = 10.0 if err == 0.0 else min(10.0, 0.9 * err ** (-1.0 / 8.0))
                    if rej: fac = min(1.0, fac)
                    t = t + hh
                    for i in range(N): y[i] = yn[i]; fy[i] = fn[i]
                    rej = False
                    if not last: h = hh * fac
                    break
                else:
                    # a non-finite trial (overflow of the polynomial) makes err NaN; the frozen formula would keep hh NaN
                    hh = hh * (max(0.2, 0.9 * err ** (-1.0 / 8.0)) if np.isfinite(err) else 0.2); last = False; rej = True; h = hh
                    if hh < 1e-14 * max(1.0, abs(t)): status = 2; break
            nstep += 1
            if status != 0: break
            if nstep > max_steps: status = 3; break
            big = 0.0
            for i in range(2 * M):
                if abs(y[i]) > big: big = abs(y[i])
            if not (big < blow): status = 1; break
        if status != 0:
            for k in range(jj, tout.size):
                for i in range(N): Y[k, i] = np.nan
            break
        for i in range(N): Y[jj, i] = y[i]
    return Y, nfev, nstep, status, h, t

class SSMSystem:
    is_ssm = True
    def __init__(self, path):
        d = loadmat(path); self.meta = {k: d[k] for k in ('modes', 'order', 'style', 'reltol', 'build_s')}
        K = int(d['order'].item()); lam = d['lam'].ravel(); self.n = M = lam.size // 2
        assert np.allclose(lam[1::2], lam[::2].conj()) and np.all(lam[::2].imag > 0)
        self.V, self.Wadj, self.B = d['V'], d['Wadj'], d['B']; assert np.allclose(self.V[:, 1::2], self.V[:, ::2].conj())
        ex = np.vstack([d[f'R0i{k}'] for k in range(1, K + 1) if d[f'R0i{k}'].size]).astype(int)
        co = np.hstack([d[f'R0c{k}'] for k in range(1, K + 1) if d[f'R0i{k}'].size]).astype(complex)
        self.sym_err = self._conj_err(ex, co)
        self.par, self.var, pos = _tree(ex); C = np.zeros((self.par.size, M), complex); C[pos] = co[::2].T
        self.CR, self.CI = np.ascontiguousarray(C.real), np.ascontiguousarray(C.imag)
        wx = np.vstack([d[f'W0i{k}'] for k in range(1, K + 1) if d[f'W0i{k}'].size]).astype(int)
        self.wc = np.hstack([d[f'W0c{k}'] for k in range(1, K + 1) if d[f'W0i{k}'].size]).astype(complex)
        self.wpar, self.wvar, self.wpos = _tree(wx)
        self.kap = np.array([float(d['kappa1'].item()), float(d['kappa2'].item())])
        self.W1 = np.stack([d['W1c1'].ravel(), d['W1c2'].ravel()], 1).astype(complex)
        R1 = np.stack([d['R1c1'].ravel(), d['R1c2'].ravel()], 1).astype(complex); self.F = np.ascontiguousarray(R1[::2]); self.R1 = R1
        self.x_ref = np.zeros(M); self.Om = float(d['Om'].item()); self.last = {}
    def _conj_err(self, ex, co):
        """R0 must commute with complex conjugation: coeff(conj row, conj exponent) = conj(coeff)."""
        D = {tuple(e): c for e, c in zip(ex, co.T)}; w = 0.0; s = np.abs(co).max()
        for e, c in D.items():
            f = np.array(e).reshape(-1, 2)[:, ::-1].ravel(); g = D.get(tuple(f), np.zeros(len(c)))
            w = max(w, np.abs(g.reshape(-1, 2)[:, ::-1].ravel() - c.conj()).max() / s)
        return float(w)
    def P(self, y):
        y = np.atleast_2d(y); q = y[:, :self.n] + 1j * y[:, self.n:]; p = np.empty((len(y), 2 * self.n), complex); p[:, ::2] = q; p[:, 1::2] = q.conj(); return p
    def lift(self, y, t, A):
        p = self.P(y); m = np.empty((len(p), self.wpar.size), complex)
        for i in range(self.wpar.size): m[:, i] = p[:, self.wvar[i]] * (1 if self.wpar[i] < 0 else m[:, self.wpar[i]])
        z = (m[:, self.wpos] @ self.wc.T).real
        return z + A * (np.exp(1j * self.Om * np.atleast_1d(t)[:, None] * self.kap[None]) @ self.W1.T).real
    def project(self, z, A):
        """Reduced coordinates of the physical state z at t = 0: spectral projection of z minus the forced part of the map."""
        q = self.Wadj.conj().T @ self.B @ (z - A * self.W1.sum(1).real); return np.r_[q[::2].real, q[::2].imag]
    def rhs(self, t, y, A, Om):
        o = np.zeros(2 * self.n); _rhs(float(t), np.asarray(y, float), 0, self.n, float(A), float(Om), self.par, self.var, self.CR, self.CI, self.F, self.kap, o); return o

def make_integrate(gc, base):
    def integrate(sys, z0, t0, tout, A, Om, ntan=0, rtol=1e-10, atol=1e-12, max_steps=10**9, blow=1e6, h0=None):
        if not getattr(sys, 'is_ssm', False):
            return base(sys, z0, t0, tout, A, Om, ntan=ntan, rtol=rtol, atol=atol, max_steps=max_steps, blow=blow, h0=h0)
        z0 = np.ascontiguousarray(np.asarray(z0, float)); tout = np.ascontiguousarray(np.atleast_1d(np.asarray(tout, float)))
        if h0 is None: h0 = 1e-3 * (2 * np.pi / max(Om, 1e-12))
        Y, nfev, nstep, status, h, t = _integ(z0, float(t0), tout, float(rtol), float(atol), int(ntan), sys.n, float(A), float(Om), sys.par, sys.var,
            sys.CR, sys.CI, sys.F, sys.kap, gc._A, gc._B, gc._C, gc._E3, gc._E5, float(h0), int(max_steps), float(blow))
        sys.last = dict(status=int(status), t=float(t)); return Y, dict(nfev=int(nfev), nstep=int(nstep), status=int(status), h_last=float(h))
    return integrate
