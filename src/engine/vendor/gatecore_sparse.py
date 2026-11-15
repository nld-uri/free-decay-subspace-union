"""Study C, Phase 1 gate: shared full-model machinery.

Every system in the gate is written with unit mass matrix,

    x'' + C x' + K x + f(x) = A b cos(Omega t),

    f_i(x) = sum Q_ijk x_j x_k + sum C3_ijkl x_j x_k x_l + sum_e k_e (g_e . x)^p_e g_e_i,

with K and C dense (n, n), Q and C3 stored as COO lists (only nonzero entries) and
rank-one elements (g_e, k_e, p_e).  This covers all four gate systems:
S1 (rank-one cubic spring, rank-one dashpot folded into C), S2 (von Karman quadratic and
cubic tensors), S3 (slow-fast tensors), S4 (chain with a double-well element).

Contents
--------
* ``ForcedSystem``          container + numba parameter pack
* ``integrate``             DOP853 (scipy tableau and controller, numba), state plus
                            optional tangent columns; outputs at requested times
* ``shoot``                 Newton shooting for period-k orbits of the forced system
* ``continue_branch``       pseudo-arclength continuation in log A or Omega with Floquet
                            multipliers and fold / PD / NS / BP detection
* ``settle_and_classify``   long settled integration, stroboscopic section, period test
                            with Newton confirmation, largest Lyapunov exponent

Threads: import sets OMP/MKL/OPENBLAS/VECLIB to 1 if unset (lab rule on the shared
machine).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import tempfile; os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "numba_cache_studyC"))
import time
import numpy as np
from numba import njit
from scipy.integrate._ivp import dop853_coefficients as _D

_A = np.ascontiguousarray(_D.A[:12, :12])
_B = _D.B.copy()
_C = _D.C[:12].copy()
_E3 = _D.E3.copy()
_E5 = _D.E5.copy()


# =============================================================================== system
class ForcedSystem:
    """x'' + C x' + K x + f(x) = A b cos(Omega t), unit mass.

    Q   : list/array of (i, j, k, value)        (COO, zero-based)
    C3  : list/array of (i, j, k, l, value)
    elements : list of (g (n,), k_e, p_e) rank-one power-law elements
    x_ref : reference equilibrium used for amplitude measures (default origin)
    """

    def __init__(self, K, C, b, Q=None, C3=None, elements=(), name="", labels=None,
                 meta=None, x_ref=None):
        self.K = np.ascontiguousarray(np.asarray(K, float))
        self.C = np.ascontiguousarray(np.asarray(C, float))
        self.n = n = self.K.shape[0]
        self.b = np.ascontiguousarray(np.asarray(b, float).reshape(n))
        if Q is None or len(Q) == 0:
            self.qidx = np.zeros((0, 3), np.int64); self.qval = np.zeros(0)
        else:
            Q = np.asarray(Q, float)
            self.qidx = np.ascontiguousarray(Q[:, :3].astype(np.int64)); self.qval = np.ascontiguousarray(Q[:, 3])
        if C3 is None or len(C3) == 0:
            self.cidx = np.zeros((0, 4), np.int64); self.cval = np.zeros(0)
        else:
            C3 = np.asarray(C3, float)
            self.cidx = np.ascontiguousarray(C3[:, :4].astype(np.int64)); self.cval = np.ascontiguousarray(C3[:, 4])
        if len(elements):
            self.G = np.ascontiguousarray(np.array([np.asarray(g, float) for g, _, _ in elements]))
            self.ke = np.array([float(k) for _, k, _ in elements])
            self.pe = np.array([int(p) for _, _, p in elements], np.int64)
        else:
            self.G = np.zeros((0, n)); self.ke = np.zeros(0); self.pe = np.zeros(0, np.int64)
        self.name = name
        self.labels = labels if labels is not None else [f"x{i+1}" for i in range(n)]
        self.meta = {} if meta is None else dict(meta)
        self.x_ref = np.zeros(n) if x_ref is None else np.asarray(x_ref, float)

    # ------------------------------------------------------------------ helpers
    def with_forcing(self, b):
        s = ForcedSystem.__new__(ForcedSystem)
        s.__dict__.update(self.__dict__)
        s.b = np.ascontiguousarray(np.asarray(b, float).reshape(self.n))
        return s

    def pack(self, A, Om):
        return (self.K, self.C, self.b, float(A), float(Om), self.qidx, self.qval,
                self.cidx, self.cval, self.G, self.ke, self.pe)

    def fnl(self, x):
        out = np.zeros(self.n)
        _fnl(np.asarray(x, float), self.qidx, self.qval, self.cidx, self.cval,
             self.G, self.ke, self.pe, out)
        return out

    def jac_nl(self, x):
        J = np.zeros((self.n, self.n))
        _jnl(np.asarray(x, float), self.qidx, self.qval, self.cidx, self.cval,
             self.G, self.ke, self.pe, J)
        return J

    def rhs(self, t, z, A, Om):
        out = np.zeros(2 * self.n)
        _deriv(float(t), np.asarray(z, float), 0, *self.pack(A, Om), out)
        return out

    def potential_nl(self, x):
        """Nonlinear potential (valid when Q, C3 are symmetric potential tensors)."""
        x = np.asarray(x, float)
        V = 0.0
        for (i, j, k), q in zip(self.qidx, self.qval):
            V += q * x[i] * x[j] * x[k] / 3.0
        for (i, j, k, l), c in zip(self.cidx, self.cval):
            V += c * x[i] * x[j] * x[k] * x[l] / 4.0
        for g, k, p in zip(self.G, self.ke, self.pe):
            s = g @ x
            V += k * s ** (p + 1) / (p + 1)
        return V

    def equilibria_newton(self, x0, tol=1e-13, maxit=60):
        x = np.asarray(x0, float).copy()
        for _ in range(maxit):
            r = self.K @ x + self.fnl(x)
            J = self.K + self.jac_nl(x)
            dx = np.linalg.solve(J, -r)
            x += dx
            if np.linalg.norm(dx) < tol * max(1.0, np.linalg.norm(x)):
                break
        return x


# =============================================================================== kernels
@njit(cache=True)
def _fnl(x, qidx, qval, cidx, cval, G, ke, pe, out):
    n = x.size
    for i in range(n):
        out[i] = 0.0
    for m in range(qval.size):
        out[qidx[m, 0]] += qval[m] * x[qidx[m, 1]] * x[qidx[m, 2]]
    for m in range(cval.size):
        out[cidx[m, 0]] += cval[m] * x[cidx[m, 1]] * x[cidx[m, 2]] * x[cidx[m, 3]]
    for e in range(ke.size):
        s = 0.0
        for i in range(n):
            s += G[e, i] * x[i]
        sp = 1.0
        for _ in range(pe[e]):
            sp *= s
        for i in range(n):
            out[i] += ke[e] * sp * G[e, i]


@njit(cache=True)
def _jnl(x, qidx, qval, cidx, cval, G, ke, pe, J):
    n = x.size
    for i in range(n):
        for j in range(n):
            J[i, j] = 0.0
    for m in range(qval.size):
        i = qidx[m, 0]; j = qidx[m, 1]; k = qidx[m, 2]; q = qval[m]
        J[i, j] += q * x[k]
        J[i, k] += q * x[j]
    for m in range(cval.size):
        i = cidx[m, 0]; j = cidx[m, 1]; k = cidx[m, 2]; l = cidx[m, 3]; c = cval[m]
        J[i, j] += c * x[k] * x[l]
        J[i, k] += c * x[j] * x[l]
        J[i, l] += c * x[j] * x[k]
    for e in range(ke.size):
        s = 0.0
        for i in range(n):
            s += G[e, i] * x[i]
        p = pe[e]
        if p == 0:
            continue
        sp = 1.0
        for _ in range(p - 1):
            sp *= s
        fac = ke[e] * p * sp
        for i in range(n):
            for j in range(n):
                J[i, j] += fac * G[e, i] * G[e, j]


@njit(cache=True)
def _deriv(t, z, ntan, K, C, b, A, Om, qidx, qval, cidx, cval, G, ke, pe, out):
    n = b.size
    x = z[:n]
    v = z[n:2 * n]
    f = np.empty(n)
    _fnl(x, qidx, qval, cidx, cval, G, ke, pe, f)
    ft = A * np.cos(Om * t)
    for i in range(n):
        acc = b[i] * ft - f[i]
        for j in range(n):
            acc -= K[i, j] * x[j] + C[i, j] * v[j]
        out[i] = v[i]
        out[n + i] = acc
    if ntan > 0:
        J = np.empty((n, n))
        _jnl(x, qidx, qval, cidx, cval, G, ke, pe, J)
        for i in range(n):
            for j in range(n):
                J[i, j] += K[i, j]
        # Skip exactly zero Jacobian/damping pairs. Preserve the original j-order
        # and arithmetic for every nonzero pair; no tolerance or approximation.
        nz = np.empty((n, n), dtype=np.int64)
        counts = np.zeros(n, dtype=np.int64)
        for i in range(n):
            for j in range(n):
                if J[i, j] != 0.0 or C[i, j] != 0.0:
                    nz[i, counts[i]] = j
                    counts[i] += 1
        for c in range(ntan):
            off = 2 * n + c * 2 * n
            for i in range(n):
                acc = 0.0
                for jj in range(counts[i]):
                    j = nz[i, jj]
                    acc -= J[i, j] * z[off + j] + C[i, j] * z[off + n + j]
                out[off + i] = z[off + n + i]
                out[off + n + i] = acc


@njit(cache=True)
def _integrate(z0, t0, tout, rtol, atol, ntan, K, C, b, A, Om, qidx, qval, cidx, cval,
               G, ke, pe, AA, BB, CC, E3, E5, h0, max_steps, blow):
    N = z0.size
    Y = np.empty((tout.size, N))
    y = z0.copy(); t = t0
    KK = np.empty((13, N))
    fy = np.empty(N)
    _deriv(t, y, ntan, K, C, b, A, Om, qidx, qval, cidx, cval, G, ke, pe, fy)
    h = h0
    nfev = 1; nstep = 0; rej = False; status = 0
    tmp = np.empty(N); yn = np.empty(N); fn = np.empty(N)
    for jj in range(tout.size):
        T = tout[jj]
        while t < T - 1e-13 * max(1.0, abs(T)):
            hh = min(h, T - t); last = hh < h
            while True:
                for i in range(N):
                    KK[0, i] = fy[i]
                for s in range(1, 12):
                    for i in range(N):
                        acc = 0.0
                        for r in range(s):
                            acc += AA[s, r] * KK[r, i]
                        tmp[i] = y[i] + hh * acc
                    _deriv(t + CC[s] * hh, tmp, ntan, K, C, b, A, Om, qidx, qval, cidx,
                           cval, G, ke, pe, KK[s])
                for i in range(N):
                    acc = 0.0
                    for r in range(12):
                        acc += BB[r] * KK[r, i]
                    yn[i] = y[i] + hh * acc
                _deriv(t + hh, yn, ntan, K, C, b, A, Om, qidx, qval, cidx, cval, G, ke,
                       pe, fn)
                for i in range(N):
                    KK[12, i] = fn[i]
                nfev += 12
                n5 = 0.0; n3 = 0.0
                for i in range(N):
                    sc = atol + max(abs(y[i]), abs(yn[i])) * rtol
                    e5 = 0.0; e3 = 0.0
                    for r in range(13):
                        e5 += E5[r] * KK[r, i]; e3 += E3[r] * KK[r, i]
                    e5 /= sc; e3 /= sc
                    n5 += e5 * e5; n3 += e3 * e3
                if n5 == 0.0 and n3 == 0.0:
                    err = 0.0
                else:
                    err = hh * n5 / np.sqrt((n5 + 0.01 * n3) * N)
                if err < 1.0:
                    fac = 10.0 if err == 0.0 else min(10.0, 0.9 * err ** (-1.0 / 8.0))
                    if rej:
                        fac = min(1.0, fac)
                    t = t + hh
                    for i in range(N):
                        y[i] = yn[i]; fy[i] = fn[i]
                    rej = False
                    if not last:
                        h = hh * fac
                    break
                else:
                    hh = hh * max(0.2, 0.9 * err ** (-1.0 / 8.0)); last = False; rej = True
                    h = hh
                    if hh < 1e-14 * max(1.0, abs(t)):
                        status = 2
                        break
            nstep += 1
            if status != 0:
                break
            if nstep > max_steps:
                status = 3
                break
            big = 0.0
            for i in range(2 * b.size):
                if abs(y[i]) > big:
                    big = abs(y[i])
            if not (big < blow):
                status = 1
                break
        if status != 0:
            for k in range(jj, tout.size):
                for i in range(N):
                    Y[k, i] = np.nan
            break
        for i in range(N):
            Y[jj, i] = y[i]
    return Y, nfev, nstep, status, h


def integrate(sys, z0, t0, tout, A, Om, ntan=0, rtol=1e-10, atol=1e-12, max_steps=10**9,
              blow=1e6, h0=None):
    """Integrate state (and ntan tangent columns appended to z0) to the times tout.

    z0 : (2n,) state, or (2n + 2n*ntan,) state + tangent columns.
    Returns Y (len(tout), len(z0)), info dict.  status 0 ok, 1 blow-up, 2 step underflow,
    3 too many steps.  Error control covers every component (state and tangent)."""
    z0 = np.ascontiguousarray(np.asarray(z0, float))
    tout = np.ascontiguousarray(np.atleast_1d(np.asarray(tout, float)))
    if h0 is None:
        h0 = 1e-3 * (2 * np.pi / max(Om, 1e-12))
    Y, nfev, nstep, status, h = _integrate(z0, float(t0), tout, float(rtol), float(atol),
                                           int(ntan), *sys.pack(A, Om), _A, _B, _C, _E3,
                                           _E5, float(h0), int(max_steps), float(blow))
    return Y, dict(nfev=int(nfev), nstep=int(nstep), status=int(status), h_last=float(h))


def flow_map(sys, z0, A, Om, k=1, tangent=False, rtol=1e-11, atol=1e-13, t0=0.0):
    """k-period map from phase t0.  With tangent=True also returns the monodromy (2n, 2n)."""
    n2 = 2 * sys.n
    T = 2 * np.pi / Om
    if tangent:
        zz = np.concatenate([z0, np.eye(n2).T.ravel()])     # columns stacked
        Y, info = integrate(sys, zz, t0, [t0 + k * T], A, Om, ntan=n2, rtol=rtol, atol=atol)
        y = Y[-1]
        M = y[n2:].reshape(n2, n2).T
        return y[:n2], M, info
    Y, info = integrate(sys, z0, t0, [t0 + k * T], A, Om, rtol=rtol, atol=atol)
    return Y[-1], None, info


# =============================================================================== shooting
def _param_set(A, Om, pname, p):
    if pname == "logA":
        return float(np.exp(p)), Om
    if pname == "A":
        return float(p), Om
    if pname == "Om":
        return A, float(p)
    raise ValueError(pname)


def _residual(sys, z0, A, Om, k, rtol, atol, tangent):
    zk, M, info = flow_map(sys, z0, A, Om, k, tangent, rtol, atol)
    return zk - z0, M, info


def shoot(sys, z0, A, Om, k=1, tol=1e-10, maxit=25, rtol=1e-11, atol=1e-13, damping=True):
    """Newton shooting for a period-k orbit (period k*2pi/Om) at fixed (A, Om).
    Returns dict(z0, mult, M, converged, it, res)."""
    z = np.asarray(z0, float).copy()
    n2 = 2 * sys.n
    res = np.inf
    for it in range(maxit):
        R, M, info = _residual(sys, z, A, Om, k, rtol, atol, True)
        if info["status"] != 0:
            return dict(z0=z, converged=False, it=it, res=np.inf, mult=None, M=None)
        res = np.linalg.norm(R) / max(1.0, np.linalg.norm(z))
        if res < tol:
            mult = np.linalg.eigvals(M)
            return dict(z0=z, converged=True, it=it, res=res, mult=mult, M=M)
        try:
            dz = np.linalg.solve(M - np.eye(n2), -R)
        except np.linalg.LinAlgError:
            return dict(z0=z, converged=False, it=it, res=res, mult=None, M=None)
        if damping:
            lam = 1.0
            for _ in range(8):
                zt = z + lam * dz
                Rt, _, inf2 = _residual(sys, zt, A, Om, k, rtol, atol, False)
                if inf2["status"] == 0 and np.linalg.norm(Rt) < np.linalg.norm(R) * (1 - 0.25 * lam):
                    break
                lam *= 0.5
            z = z + lam * dz
        else:
            z = z + dz
    return dict(z0=z, converged=False, it=maxit, res=res, mult=None, M=None)


# =============================================================================== continuation
def classify_multipliers(mu, tol_im=1e-7):
    """Counts of multipliers outside the unit circle by kind."""
    mu = np.asarray(mu)
    out_plus = out_minus = out_cplx = 0
    for m in mu:
        if abs(m) <= 1.0:
            continue
        if abs(m.imag) <= tol_im * max(1.0, abs(m)):
            if m.real > 0:
                out_plus += 1
            else:
                out_minus += 1
        else:
            out_cplx += 1
    return out_plus, out_minus, out_cplx


def continue_branch(sys, z0, A, Om, pname="logA", p_end=None, k=1, ds=0.02, ds_min=1e-6,
                    ds_max=0.1, max_pts=600, tol=1e-10, rtol=1e-11, atol=1e-13,
                    direction=+1, zscale=None, log=None, wall=None, p_bounds=None,
                    amp_fun=None, dp_max=None, initial_tangent=None):
    """Pseudo-arclength continuation of a period-k orbit of the forced system.

    pname: 'logA' (parameter p = ln A, Om fixed), 'A', or 'Om' (A fixed).
    The unknown is u = (z0 / zscale, p); arclength measured in that scaling.
    Returns dict with arrays p, A, Om, z0 (npts, 2n), mult (npts, 2n), stable, tangent_p,
    and a list of detected events (fold, PD, NS, BP) with interpolated locations."""
    t_start = time.time()
    n2 = 2 * sys.n
    p0 = {"logA": np.log(A), "A": A, "Om": Om}[pname]
    if amp_fun is None:
        amp_fun = lambda z: float(np.linalg.norm(z[:sys.n] - sys.x_ref))
    sh = shoot(sys, z0, A, Om, k, tol=tol, rtol=rtol, atol=atol)
    if not sh["converged"]:
        raise RuntimeError("initial shooting failed (res %.2e)" % sh["res"])
    z = sh["z0"]
    if zscale is None:
        # block-scalar scaling: one scale for displacements, one for velocities
        nn = sys.n
        sx = max(np.abs(z[:nn]).max(), 1e-12); sv = max(np.abs(z[nn:]).max(), 1e-12)
        zscale = np.concatenate([np.full(nn, sx), np.full(nn, sv)])
    zscale = np.asarray(zscale, float) * np.ones(n2)

    def resid_and_jac(zz, pp, need_jac=True):
        Ap, Omp = _param_set(A, Om, pname, pp)
        R, M, info = _residual(sys, zz, Ap, Omp, k, rtol, atol, need_jac)
        if info["status"] != 0:
            return None, None, None
        if not need_jac:
            return R, None, None
        dp = 1e-6 * max(1.0, abs(pp))
        A1, O1 = _param_set(A, Om, pname, pp + dp)
        A2, O2 = _param_set(A, Om, pname, pp - dp)
        R1, _, i1 = _residual(sys, zz, A1, O1, k, rtol, atol, False)
        R2, _, i2 = _residual(sys, zz, A2, O2, k, rtol, atol, False)
        if i1["status"] != 0 or i2["status"] != 0:
            return None, None, None
        Jp = (R1 - R2) / (2 * dp)
        if not (np.all(np.isfinite(Jp)) and np.all(np.isfinite(M))):
            return None, None, None
        Jx = (M - np.eye(n2)) * zscale[None, :]       # derivative wrt scaled state
        return R, np.hstack([Jx, Jp[:, None]]), M

    R, J, M = resid_and_jac(z, p0)
    # tangent: null vector of J (n2 x n2+1)
    def null_tangent(J, prev=None):
        _, _, Vt = np.linalg.svd(J)
        tv = Vt[-1]
        if prev is not None:
            if tv @ prev < 0:
                tv = -tv
        return tv / np.linalg.norm(tv)

    tvec = null_tangent(J)
    if initial_tangent is not None:
        if tvec @ np.asarray(initial_tangent) < 0:
            tvec = -tvec
    elif np.sign(tvec[-1]) != np.sign(direction) and abs(tvec[-1]) > 1e-12:
        tvec = -tvec
    u = np.concatenate([z / zscale, [p0]])
    P, Z, MU, TP, AMP, NIT = [p0], [z.copy()], [np.linalg.eigvals(M)], [tvec[-1]], [amp_fun(z)], [0]
    events = []
    ds_cur = ds
    npts = 1
    while npts < max_pts:
        if wall is not None and time.time() - t_start > wall:
            break
        if dp_max is not None and abs(ds_cur * tvec[-1]) > dp_max:
            ds_cur = dp_max / abs(tvec[-1])
        up = u + ds_cur * tvec
        uc = up.copy()
        ok = False
        for it in range(12):
            zz = uc[:-1] * zscale; pp = uc[-1]
            R, J, M = resid_and_jac(zz, pp)
            if R is None:
                break
            F = np.concatenate([R, [tvec @ (uc - up)]])
            Jaug = np.vstack([J, tvec[None, :]])
            try:
                du = np.linalg.solve(Jaug, -F)
            except np.linalg.LinAlgError:
                break
            uc = uc + du
            if np.linalg.norm(du) < 1e-9 * max(1.0, np.linalg.norm(uc)) and \
                    np.linalg.norm(R) / max(1.0, np.linalg.norm(zz)) < 1e2 * tol:
                zz = uc[:-1] * zscale; pp = uc[-1]
                R, J, M = resid_and_jac(zz, pp)
                if R is not None and np.linalg.norm(R) / max(1.0, np.linalg.norm(zz)) < tol * 10:
                    ok = True
                break
        if not ok:
            ds_cur *= 0.5
            if ds_cur < ds_min:
                if log:
                    log("continuation: step underflow at p=%.6g" % u[-1])
                break
            continue
        try:
            tnew = null_tangent(J, tvec)
        except np.linalg.LinAlgError:
            ds_cur *= 0.5
            if ds_cur < ds_min:
                break
            continue
        # branch-jump guards: the corrector must stay close to the predictor and the
        # tangent must not turn sharply; otherwise halve the step and retry
        dist = np.linalg.norm(uc - up)
        if (dist > 0.5 * ds_cur or tnew @ tvec < 0.9) and ds_cur > 4 * ds_min:
            ds_cur *= 0.5
            continue
        u = uc; tvec = tnew
        mu = np.linalg.eigvals(M)
        P.append(u[-1]); Z.append(u[:-1] * zscale); MU.append(mu); TP.append(tvec[-1])
        AMP.append(amp_fun(u[:-1] * zscale)); NIT.append(it)
        npts += 1
        ds_cur = min(ds_max, ds_cur * (1.3 if it <= 3 else (1.0 if it <= 5 else 0.6)))
        if log and npts % 20 == 0:
            Ap, Omp = _param_set(A, Om, pname, u[-1])
            log("  pt %d  A=%.5g Om=%.6g amp=%.4g max|mu|=%.4f ds=%.3g" %
                (npts, Ap, Omp, AMP[-1], np.abs(mu).max(), ds_cur))
        if p_end is not None:
            if (direction > 0 and u[-1] >= p_end) or (direction < 0 and u[-1] <= p_end):
                break
        if p_bounds is not None and not (p_bounds[0] <= u[-1] <= p_bounds[1]):
            break
    P = np.array(P); Z = np.array(Z); MU = np.array(MU); TP = np.array(TP)
    Avals = np.array([_param_set(A, Om, pname, p)[0] for p in P])
    Omvals = np.array([_param_set(A, Om, pname, p)[1] for p in P])
    stable = np.array([np.abs(m).max() < 1.0 for m in MU])
    events = detect_events(P, MU, TP, Avals, Omvals, np.array(AMP))
    return dict(pname=pname, k=k, p=P, A=Avals, Om=Omvals, z0=Z, mult=MU, stable=stable,
                tangent_p=TP, amp=np.array(AMP), events=events, nit=np.array(NIT),
                zscale=zscale, tangent_scaled=tvec.copy(), ds_final=ds_cur, wall=time.time() - t_start, tol=tol, rtol=rtol)


def detect_events(P, MU, TP, Avals, Omvals, AMP):
    """Fold (tangent p-component changes sign), PD (real multiplier crosses -1),
    NS (complex pair crosses |mu| = 1), BP (real multiplier crosses +1 without a fold).
    Locations by linear interpolation of the test function between adjacent points."""
    ev = []
    cnt = [classify_multipliers(m) for m in MU]
    for i in range(len(P) - 1):
        a, b = cnt[i], cnt[i + 1]
        fold = np.sign(TP[i]) != np.sign(TP[i + 1]) and TP[i] != 0
        if fold:
            w = TP[i] / (TP[i] - TP[i + 1])
            ev.append(dict(kind="fold", i=i, w=float(w),
                           p=float(P[i] + w * (P[i + 1] - P[i])),
                           A=float(Avals[i] + w * (Avals[i + 1] - Avals[i])),
                           Om=float(Omvals[i] + w * (Omvals[i + 1] - Omvals[i])),
                           amp=float(AMP[i] + w * (AMP[i + 1] - AMP[i])),
                           bracket=[float(P[i]), float(P[i + 1])]))
        if a[0] != b[0] and not fold:
            ev.append(_interp_event("BP", i, P, MU, Avals, Omvals, AMP, kind_sel="plus"))
        if a[1] != b[1]:
            ev.append(_interp_event("PD", i, P, MU, Avals, Omvals, AMP, kind_sel="minus"))
        if a[2] != b[2]:
            ev.append(_interp_event("NS", i, P, MU, Avals, Omvals, AMP, kind_sel="cplx"))
    return ev


def _crit(mu, kind_sel):
    """Return (modulus, angle/2pi) of the critical multiplier of the requested kind."""
    best = None
    for m in mu:
        isreal = abs(m.imag) <= 1e-7 * max(1.0, abs(m))
        if kind_sel == "plus" and isreal and m.real > 0:
            c = m
        elif kind_sel == "minus" and isreal and m.real < 0:
            c = m
        elif kind_sel == "cplx" and not isreal:
            c = m
        else:
            continue
        if best is None or abs(abs(c) - 1) < abs(abs(best) - 1):
            best = c
    return best


def _interp_event(kind, i, P, MU, Avals, Omvals, AMP, kind_sel):
    c1 = _crit(MU[i], kind_sel); c2 = _crit(MU[i + 1], kind_sel)
    if c1 is None or c2 is None:
        w = 0.5
        ang = None
    else:
        f1, f2 = abs(c1) - 1, abs(c2) - 1
        w = 0.5 if f1 == f2 else float(np.clip(f1 / (f1 - f2), 0, 1))
        a1 = abs(np.angle(c1)); a2 = abs(np.angle(c2))
        ang = float((a1 + w * (a2 - a1)) / (2 * np.pi))
    d = dict(kind=kind, i=i, w=w, p=float(P[i] + w * (P[i + 1] - P[i])),
             A=float(Avals[i] + w * (Avals[i + 1] - Avals[i])),
             Om=float(Omvals[i] + w * (Omvals[i + 1] - Omvals[i])),
             amp=float(AMP[i] + w * (AMP[i + 1] - AMP[i])),
             bracket=[float(P[i]), float(P[i + 1])],
             direction=("loses" if np.abs(MU[i + 1]).max() > np.abs(MU[i]).max() else "gains"))
    if ang is not None:
        d["angle_over_2pi"] = ang
    return d


# =============================================================================== settled runs
def lyapunov_max(sys, z, A, Om, n_per, rtol=1e-10, atol=1e-12, seed=0, t0=0.0):
    """Largest Lyapunov exponent per forcing period (natural log), Benettin with one
    tangent vector renormalized every period.  Returns (lam, lam_first_half, lam_second_half,
    z_end)."""
    rng = np.random.default_rng(seed)
    n2 = 2 * sys.n
    w = rng.standard_normal(n2); w /= np.linalg.norm(w)
    T = 2 * np.pi / Om
    logs = np.empty(n_per)
    y = np.concatenate([z, w])
    t = t0
    # integrate in chunks of 1 period
    for j in range(n_per):
        Y, info = integrate(sys, y, t, [t + T], A, Om, ntan=1, rtol=rtol, atol=atol)
        if info["status"] != 0:
            return np.nan, np.nan, np.nan, None
        y = Y[-1].copy()
        nw = np.linalg.norm(y[n2:])
        logs[j] = np.log(nw)
        y[n2:] /= nw
        t += T
    h = n_per // 2
    return float(logs.mean()), float(logs[:h].mean()), float(logs[h:].mean()), y[:n2]


def strobe(sys, z0, A, Om, n_skip, n_samp, rtol=1e-10, atol=1e-12, n_dense=0, dense_per=0):
    """Integrate n_skip periods (discarded), then return n_samp+1 stroboscopic states
    at t = kT and, optionally, a dense record of the last dense_per periods with n_dense
    points per period (to check cross-well motion and plot orbits)."""
    T = 2 * np.pi / Om
    out = {}
    tk = (n_skip + np.arange(n_samp + 1)) * T
    if n_skip > 0:
        Y0, info0 = integrate(sys, z0, 0.0, [n_skip * T], A, Om, rtol=rtol, atol=atol)
        if info0["status"] != 0:
            return None
        zs = Y0[-1]
    else:
        zs = np.asarray(z0, float)
    Y, info = integrate(sys, zs, n_skip * T, tk, A, Om, rtol=rtol, atol=atol)
    if info["status"] != 0:
        return None
    out["S"] = Y
    out["nfev"] = info["nfev"]
    if dense_per:
        t0 = tk[-1]
        td = t0 + np.arange(1, dense_per * n_dense + 1) * (T / n_dense)
        Yd, infod = integrate(sys, Y[-1], t0, td, A, Om, rtol=rtol, atol=atol)
        out["dense"] = Yd
        out["t_dense"] = td
    return out


def period_test(S, mmax=64, tol=1e-6):
    """Smallest m <= mmax with max_i ||S[i+m]-S[i]|| <= tol * scale over the section
    (scale = max state norm on the section).  Returns (m or 0, mismatch profile)."""
    scale = np.max(np.linalg.norm(S, axis=1))
    best = np.empty(mmax)
    for m in range(1, mmax + 1):
        if S.shape[0] <= m + 1:
            best[m - 1] = np.inf
            continue
        best[m - 1] = np.max(np.linalg.norm(S[m:] - S[:-m], axis=1)) / scale
    hit = np.where(best <= tol)[0]
    return (int(hit[0] + 1) if hit.size else 0), best


def settle_and_classify(sys, z0, A, Om, n_set=1000, n_samp=400, n_lyap=1000, mmax=64,
                        per_tol=1e-6, newton_tol=1e-10, lam_chaos=0.01, lam_qp=0.003,
                        rtol=1e-10, atol=1e-12, cross_index=None, n_dense=32, dense_per=8,
                        seed=0):
    """Classify the attractor reached from z0 at (A, Om).

    Steps: (1) integrate n_set forcing periods; (2) record n_samp+1 strobe points;
    (3) period test m <= mmax at per_tol; if it fails but the best mismatch is below 1e-2,
    Newton-shoot a period-m orbit from the last strobe point and accept it when the orbit
    converges, is stable, and the last strobe point lies within 1e-3 of it (relative);
    (4) otherwise largest Lyapunov exponent over n_lyap periods: CH if lam > lam_chaos and
    both half-window estimates exceed lam_chaos/2, QP if |lam| < lam_qp in both halves,
    UND otherwise.  cross_index: coordinate whose sign identifies the well (S4).
    Returns dict with type in {'P<m>', 'QP', 'CH', 'UND', 'DIV'}."""
    t_start = time.time()
    st = strobe(sys, z0, A, Om, n_set, n_samp, rtol, atol, n_dense=n_dense, dense_per=dense_per)
    if st is None:
        return dict(type="DIV", A=A, Om=Om, wall=time.time() - t_start)
    S = st["S"]
    n = sys.n
    m, prof = period_test(S[n_samp // 2:], mmax, per_tol)
    res = dict(A=float(A), Om=float(Om), n_set=n_set, n_samp=n_samp, z_end=S[-1].copy(),
               section=S[:, :].copy(), mismatch=prof)
    conf = None
    if m == 0:
        mb = int(np.argmin(prof) + 1)
        if prof[mb - 1] < 1e-2:
            sh = shoot(sys, S[-1], A, Om, k=mb, tol=newton_tol, maxit=20, rtol=1e-11, atol=1e-13)
            if sh["converged"] and np.abs(sh["mult"]).max() < 1.0:
                d = np.linalg.norm(S[-1] - sh["z0"]) / max(1e-12, np.linalg.norm(sh["z0"]))
                # minimal period of the converged orbit
                if d < 1e-3:
                    m = mb
                    conf = dict(dist=float(d), mult_max=float(np.abs(sh["mult"]).max()))
                    res["z_end"] = sh["z0"]
    m0 = m
    if m > 1:
        # Reduce to the minimal period.  (i) A Newton-confirmed period-m orbit is also
        # period m*j.  (ii) A strobe test can return m > 1 for a period-d orbit whose
        # decaying transient is commensurate with the forcing (S2: omega_w4/Omega = 16/41
        # exactly at Omega = omega_u1).  For each divisor d of m, Newton-shoot a period-d
        # orbit from the last strobe state; accept d when it converges, is stable, and the
        # last strobe state lies within 1e-3 (relative) of it.
        zc = res["z_end"]
        m0 = m
        for d in range(1, m0):
            if m0 % d:
                continue
            zd, _, infd = flow_map(sys, zc, A, Om, d, False, 1e-11, 1e-13)
            if infd["status"] == 0 and np.linalg.norm(zd - zc) <= 1e-7 * max(1e-12, np.linalg.norm(zc)):
                m = d
                break
            shd = shoot(sys, S[-1], A, Om, k=d, tol=newton_tol, maxit=20, rtol=1e-11, atol=1e-13)
            if shd["converged"] and np.abs(shd["mult"]).max() < 1.0:
                dd = np.linalg.norm(S[-1] - shd["z0"]) / max(1e-12, np.linalg.norm(shd["z0"]))
                if dd < 1e-3:
                    m = d
                    conf = dict(dist=float(dd), mult_max=float(np.abs(shd["mult"]).max()),
                                reduced_from=int(m0))
                    res["z_end"] = shd["z0"]
                    break
    if m > 0 and conf is not None and conf.get("reduced_from") is None and m < m0:
        # reduced by the exact-orbit test: the stored multiplier belongs to the m0-period
        # map; recompute it for the reduced period
        shm = shoot(sys, res["z_end"], A, Om, k=m, tol=newton_tol, maxit=10, rtol=1e-11, atol=1e-13)
        if shm["converged"]:
            conf = dict(conf, mult_max=float(np.abs(shm["mult"]).max()), reduced_from=int(m0))
    if m > 0:
        res["type"] = "P%d" % m
        res["period"] = m
        res["confirm"] = conf
        if conf is None:
            sh = shoot(sys, S[-1], A, Om, k=m, tol=newton_tol, maxit=10, rtol=1e-11, atol=1e-13)
            if sh["converged"]:
                res["mult_max"] = float(np.abs(sh["mult"]).max())
                res["z_end"] = sh["z0"]
        else:
            res["mult_max"] = conf["mult_max"]
    else:
        lam, l1, l2, zend = lyapunov_max(sys, S[-1], A, Om, n_lyap, rtol, atol, seed=seed,
                                         t0=(n_set + n_samp) * 2 * np.pi / Om)
        res["lyap"] = [lam, l1, l2]
        if not np.isfinite(lam):
            res["type"] = "DIV"
        elif lam > lam_chaos and l1 > lam_chaos / 2 and l2 > lam_chaos / 2:
            res["type"] = "CH"
        elif abs(lam) < lam_qp and abs(l1) < lam_qp and abs(l2) < lam_qp:
            res["type"] = "QP"
        else:
            res["type"] = "UND"
        if zend is not None:
            res["z_end"] = zend
        # rotation number estimate from the strobe sequence of the largest-variance coordinate
        X = S[:, :n] - S[:, :n].mean(0)
        try:
            U, sv, Vt = np.linalg.svd(X, full_matrices=False)
            s1 = X @ Vt[0]
            F = np.abs(np.fft.rfft(s1 * np.hanning(s1.size)))
            fr = np.fft.rfftfreq(s1.size)
            j = int(np.argmax(F[1:]) + 1)
            res["rho_peak"] = float(fr[j])
        except Exception:
            pass
    # amplitude measures
    if "dense" in st:
        Xd = st["dense"][:, :n]
        res["dense_ptp"] = np.ptp(Xd, axis=0)
        res["dense_max"] = Xd.max(0)
        res["dense_min"] = Xd.min(0)
        res["dense"] = st["dense"][:, :2 * n].copy()
        if cross_index is not None:
            xs = Xd[:, cross_index]
            res["cross_well"] = bool(xs.max() > 0 and xs.min() < 0)
        res["amp"] = float(np.max(np.linalg.norm(Xd - sys.x_ref, axis=1)))
    res["wall"] = time.time() - t_start
    return res


def galerkin_rom(sys, Phi):
    """Flat-basis Galerkin model on span(Phi) (mass-orthonormalized), exact projected
    nonlinearity, same ForcedSystem form (used here only to time the later scored phase)."""
    Phi = np.linalg.qr(np.asarray(Phi, float))[0]
    P = Phi.shape[1]
    Kr = Phi.T @ sys.K @ Phi; Cr = Phi.T @ sys.C @ Phi; br = Phi.T @ sys.b
    Q = None; C3 = None
    if sys.qval.size:
        Qd = np.zeros((P, P, P))
        for (i, j, k), q in zip(sys.qidx, sys.qval):
            Qd += q * np.einsum("a,b,c->abc", Phi[i], Phi[j], Phi[k])
        idx = np.argwhere(np.abs(Qd) > 0)
        Q = np.column_stack([idx, Qd[tuple(idx.T)]])
    if sys.cval.size:
        Cd = np.zeros((P, P, P, P))
        for (i, j, k, l), c in zip(sys.cidx, sys.cval):
            Cd += c * np.einsum("a,b,c,d->abcd", Phi[i], Phi[j], Phi[k], Phi[l])
        idx = np.argwhere(np.abs(Cd) > 0)
        C3 = np.column_stack([idx, Cd[tuple(idx.T)]])
    el = [(Phi.T @ g, k, p) for g, k, p in zip(sys.G, sys.ke, sys.pe)]
    r = ForcedSystem(Kr, Cr, br, Q=Q, C3=C3, elements=el, name=sys.name + "_rom%d" % P,
                     x_ref=Phi.T @ sys.x_ref)
    r.Phi = Phi
    return r


def wait_for_load(limit=12.0, poll=20.0, log=None):
    """Block while the 1-minute load average exceeds limit (lab rule)."""
    while os.getloadavg()[0] > limit:
        if log:
            log("load %.1f > %.1f, waiting" % (os.getloadavg()[0], limit))
        time.sleep(poll)
