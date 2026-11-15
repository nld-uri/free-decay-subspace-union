import numpy as np
import gatecore as gc
def check_record(sysm, r, n_lyap):
    """Linear-regime test.  delta_last = S_last - z* (end of the strobe window) and
    delta_end = z_end - z* (n_lyap periods later).  If the motion is a decaying transient
    onto the stable orbit z*, delta_end = M^n_lyap delta_last to linear accuracy; an
    invariant torus or chaotic set cannot satisfy that.  Accept 'slow transient' when the
    relative prediction error is below 1e-2, or below 0.2 with d_end < 0.1, or when
    d_end < 1e-4."""
    A, Om = r["A"], r["Om"]
    z_end = np.asarray(r["z_end"], float)
    sh = gc.shoot(sysm, z_end, A, Om, k=1, tol=1e-10, maxit=20, rtol=1e-11, atol=1e-13)
    out = dict(converged=bool(sh["converged"]))
    if not sh["converged"]:
        return out
    mu_all = sh["mult"]
    mu = float(np.abs(mu_all).max())
    out["mult_max"] = mu
    if mu >= 1.0:
        out["stable"] = False
        return out
    out["stable"] = True
    zs = sh["z0"]; nz = np.linalg.norm(zs)
    S = np.asarray(r["strobe_states"], float)
    dl = S[-1] - zs
    de = z_end - zs
    lam, V = np.linalg.eig(sh["M"])
    pred = (V @ (lam ** n_lyap * np.linalg.solve(V, dl))).real
    err = float(np.linalg.norm(de - pred) / max(1e-300, np.linalg.norm(de)))
    d_last = float(np.linalg.norm(dl) / nz); d_end = float(np.linalg.norm(de) / nz)
    out.update(d_last=d_last, d_end=d_end, pred_err=err, decay_pred=float(mu ** n_lyap))
    # a prediction error below 1e-2 is itself proof of the linear regime, at any distance
    out["slow_transient"] = bool(err < 1e-2 or (err < 0.2 and d_end < 0.1) or d_end < 1e-4)
    return out
