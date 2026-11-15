"""Resonance robustness matrix S_m and its reduction subspace (lab procedure, 6 Nov 2026).

Reference implementation ported here: paper 1 (paper-1-subspace-closure/code/identification)
  free_gcvd.track_windows  windowed CVD tracked from the LOW-amplitude end: the last window is
                           labeled against the linear modes, every earlier window is matched to
                           its successor by MAC (greedy, one candidate per track, in track order);
  free_gcvd.group_pairs    one candidate per characteristic pair (conjugacy pairing, realified,
                           unit-norm shapes; overdamped real pairs by shared direction);
  free_gcvd.realify        phase rotation to maximum collinearity, unit 2-norm;
  gcvd.robustness_basis /  S_m = [V^m_1 ... V^m_p] (one column per window, unit-norm shapes),
  cvd_kernel.gcvd_robustness_basis   plain SVD, natural rank = #(sigma_j/sigma_1 > 1e-3);
  free_gcvd.robust_basis   union of the per-resonance natural spans, QR, columns kept when
                           |R_jj| > 1e-8 max|R_jj|.

What is new here (declared in predeclaration Addendum 02):
  * the per-window decomposition, window edges and rank rule are parameters, so the same
    tracker runs paper 1's decomposition (for the reproduction test) or the curved-NNM
    study's (toolbox 1.1.1 ncvd.ncvd, equal windows, center=False, operator='ls',
    time_scale='auto', rank = minimum numerical rank over windows);
  * the order of the reference columns of the last window is a parameter (the study uses
    the master resonance(s) first, then the other linear modes by frequency); paper 1 used
    linear-mode order 1..n_track, which equals this order when the master is mode 1;
  * membership arm Sm-1 (backbone band) next to arm Sm-3 (paper 1: one tracked mode per window);
  * truncation of a multi-master union to P directions by normalized singular value.

Shapes: paper 1's realify returns a unit 2-norm real shape whose sign follows the eigensolver;
toolbox 1.1.1 ncvd.modal.realify is the same function followed by a sign fix (largest entry
positive).  S_m S_m^T, its singular values and its left singular subspaces do not depend on
column signs, so the two normalizations give identical S_m spans (tested).
"""
import numpy as np

__all__ = ["realify_p1", "group_pairs", "equal_edges", "min_numerical_rank", "decompose_windows",
           "track", "sm3_shapes", "sm1_members", "robustness_svd", "single_basis", "union_basis",
           "union_natural", "principal_angles_deg", "escape", "identify"]

RANK_TOL_STUDY = 1e-12       # Addendum 01 Sec. 1: numerical rank of [disp, vel] per window
NATURAL_TOL = 1e-3           # paper 1: automatic cut of S_m
KEEP_TOL = 1e-8              # paper 1 robust_basis: QR keep rule


# ----------------------------------------------------------------------------- candidates
def realify_p1(v):
    """paper 1 free_gcvd.realify, verbatim algebra: (unit-norm real shape, MPC)."""
    v = np.asarray(v, complex)
    R, I = v.real, v.imag
    R = R - R.mean(); I = I - I.mean()
    S = np.array([[R @ R, R @ I], [R @ I, I @ I]])
    ev, evec = np.linalg.eigh(S)
    mpc = ((ev[1] - ev[0]) / max(ev[1] + ev[0], 1e-300)) ** 2
    th = np.arctan2(evec[1, 1], evec[0, 1])
    w = (v * np.exp(-1j * th)).real
    nrm = np.linalg.norm(w)
    if nrm < 1e-300:
        w = v.real; nrm = max(np.linalg.norm(w), 1e-300)
    return w / nrm, float(mpc)


def group_pairs(n, lam, Vm, mac_tol=0.98, im_tol=1e-6):
    """paper 1 free_gcvd.group_pairs, verbatim logic, with the number of displacement rows n
    passed explicitly.  Returns candidates sorted by natural frequency |lam|; each has
    wn, c_hat, shape (unit-norm, real), mpc, lam (complex pole or None for an overdamped pair),
    physical (True for an underdamped pair, Im(lam) > im_tol |lam|)."""
    d = np.asarray(Vm)[:n]
    nrm = np.linalg.norm(d, axis=0)
    good = nrm > 1e-11 * max(nrm.max(), 1e-30)
    out = []
    lam = np.asarray(lam, complex)
    cx = np.where(good & (lam.imag > im_tol * np.abs(lam)))[0]
    for j in cx:
        shp, mpc = realify_p1(d[:, j])
        out.append(dict(wn=float(np.abs(lam[j])), c_hat=float(-2 * lam[j].real), shape=shp,
                        mpc=float(mpc), lam=complex(lam[j]), physical=True))
    rl = np.where(good & (np.abs(lam.imag) <= im_tol * np.abs(lam)))[0]
    if len(rl):
        dn = d[:, rl].real / np.linalg.norm(d[:, rl].real, axis=0)
        Mm = np.abs(dn.T @ dn) ** 2
        used = set()
        for ii in range(len(rl)):
            if ii in used:
                continue
            part = [jj for jj in range(len(rl)) if jj not in used and Mm[ii, jj] > mac_tol][:2]
            used.update(part)
            ls = lam[rl[part]].real
            w2 = float(ls[0] * ls[1]) if len(ls) == 2 else float(ls[0] ** 2)
            ch = float(-(ls.sum())) if len(ls) == 2 else float(-2 * ls[0])
            if w2 <= 0:
                continue
            out.append(dict(wn=np.sqrt(w2), c_hat=ch, shape=dn[:, part[0]], mpc=1.0, lam=None,
                            physical=False))
    out.sort(key=lambda z: z["wn"])
    return out


# ----------------------------------------------------------------------------- windows
def equal_edges(m, n_windows):
    """toolbox 1.1.1 ncvd.window_edges(m, n_windows): equal non-overlapping windows."""
    e = np.linspace(0, m, n_windows + 1).astype(int)
    return np.column_stack([e[:-1], e[1:]])


def min_numerical_rank(disp, vel, edges, tol=RANK_TOL_STUDY):
    """Addendum 01 Sec. 1: rank = min over windows of #(s > tol s_0) of [disp, vel]."""
    rs = []
    for a, b in edges:
        s = np.linalg.svd(np.hstack([disp[a:b], vel[a:b]]), compute_uv=False)
        rs.append(int(np.sum(s > tol * max(s[0], 1e-300))))
    return int(min(rs)), rs


def toolbox_decomposition(rank):
    """Per-window decomposition of the curved-NNM study: toolbox 1.1.1 ncvd.ncvd with the
    settings ncvd.track passes (center=False, operator='ls', time_scale='auto', rank=r).
    Returns a callable (disp, vel, acc) -> (lam, state-space shapes)."""
    import ncvd as _ncvd
    # The study used toolbox 1.1.1; archived release 1.1.2 (10.5281/zenodo.24046838) has identical defaults.
    assert _ncvd.__version__ in ("1.1.1", "1.1.2"), _ncvd.__version__

    def dec(disp, vel, acc):
        r = _ncvd.ncvd(disp, vel, acc, rank=rank, center=False, operator="ls", time_scale="auto")
        return r.lam, r.Psi, dict(res=float(r.res))
    return dec


def decompose_windows(disp, vel, acc, edges, decompose, min_samples=40):
    """Candidates of every window (None for a window paper 1 would skip)."""
    n = disp.shape[1]
    W = []
    for a, b in edges:
        if b - a < min_samples:
            W.append(None); continue
        lam, V, extra = decompose(disp[a:b], vel[a:b], acc[a:b])
        cands = group_pairs(n, lam, V)
        for c in cands:   # diagnostic only: modal amplitude, the studies' formula with M = I
            c["amp"] = float(np.sqrt(2) * (disp[a:b] @ c["shape"]).std())
        W.append(dict(cands=cands, extra=extra, edges=(int(a), int(b)),
                      n_physical_raw=int(np.sum(np.asarray(lam).imag > 1e-6 * np.abs(lam)))))
    return W


# ----------------------------------------------------------------------------- tracking
def track(wins, ref_last):
    """paper 1 free_gcvd.track_windows matching, verbatim logic.

    wins: output of decompose_windows (window order, top amplitude first).
    ref_last: (n, K) unit-norm reference shapes for the last window (linear modes), in the
    order in which the K tracks claim candidates.
    Returns pick (W, K) candidate index or -1, shape (W, K, n) (zeros where untracked, as in
    paper 1), wn (W, K) (nan where untracked), mpc (W, K), mac_ref (W, K) MAC with the
    reference the pick was made against."""
    Wn = len(wins)
    n, K = ref_last.shape
    pick = -np.ones((Wn, K), int)
    shape = np.zeros((Wn, K, n))
    wn = np.full((Wn, K), np.nan)
    mpc = np.full((Wn, K), np.nan)
    mac_ref = np.full((Wn, K), np.nan)
    prev = None
    for w in range(Wn - 1, -1, -1):
        if wins[w] is None:
            continue
        grp = wins[w]["cands"]
        if not grp:
            continue
        S = np.array([g["shape"] for g in grp]).T
        ref = ref_last if prev is None else prev
        M = np.abs(S.T @ ref) ** 2
        sel_list, used = [], set()
        for m in range(ref.shape[1]):
            order = np.argsort(-M[:, m])
            sel = next((int(j) for j in order if j not in used), None)
            if sel is None:
                sel_list.append(None); continue
            used.add(sel); sel_list.append(sel)
        newref = np.zeros((n, K))
        for m, sel in enumerate(sel_list):
            if sel is None:
                newref[:, m] = ref[:, m] if prev is not None else ref_last[:, m]
                continue
            g = grp[sel]
            pick[w, m] = sel
            shape[w, m] = g["shape"]; wn[w, m] = g["wn"]; mpc[w, m] = g["mpc"]
            mac_ref[w, m] = float(M[sel, m])
            newref[:, m] = g["shape"]
        prev = newref
    return dict(pick=pick, shape=shape, wn=wn, mpc=mpc, mac_ref=mac_ref)


def reference_order(omega, masters):
    """Declared reference order: master resonance(s) by frequency, then the other linear
    modes by frequency."""
    masters = sorted(masters, key=lambda k: omega[k])
    return list(masters) + [int(i) for i in np.argsort(omega, kind="stable") if int(i) not in masters]


# ----------------------------------------------------------------------------- membership
def sm3_shapes(tr, m):
    """Arm Sm-3 (paper 1): the tracked shape of track m in every window where it is tracked.
    Returns (shapes (p, n), windows (p,))."""
    w = np.nonzero(tr["pick"][:, m] >= 0)[0]
    return tr["shape"][w, m, :], w


def sm1_members(wins, tr, m, tracks_other=None):
    """Arm Sm-1 (backbone band): every physical candidate (Im lam > 0), in any window, whose
    natural frequency lies in [min, max] of the tracked frequency of track m over the windows.

    Returns dict(shapes (p, n), windows, cand_idx, wn, band=(lo, hi), tracked (bool per member),
    n_windows_multi = number of windows contributing more than one member,
    overlap = list of (window, other track index) where a candidate tracked as another
    resonance falls in the band)."""
    wnt = tr["wn"][:, m]
    ok = np.isfinite(wnt)
    lo, hi = float(np.min(wnt[ok])), float(np.max(wnt[ok]))
    shapes, wsel, csel, wns, tracked = [], [], [], [], []
    per_win = {}
    overlap = []
    K = tr["pick"].shape[1]
    for w, W in enumerate(wins):
        if W is None:
            continue
        for j, c in enumerate(W["cands"]):
            if not c["physical"]:
                continue
            if lo <= c["wn"] <= hi:
                shapes.append(c["shape"]); wsel.append(w); csel.append(j); wns.append(c["wn"])
                tracked.append(bool(tr["pick"][w, m] == j))
                per_win[w] = per_win.get(w, 0) + 1
                others = [k for k in range(K) if k != m and tr["pick"][w, k] == j]
                if tracks_other is not None:
                    others = [k for k in others if k in tracks_other]
                for k in others:
                    overlap.append((int(w), int(k)))
    return dict(shapes=np.array(shapes), windows=np.array(wsel, int), cand_idx=np.array(csel, int),
                wn=np.array(wns), band=(lo, hi), tracked=np.array(tracked, bool),
                n_windows_multi=int(sum(1 for v in per_win.values() if v > 1)),
                per_window_count={int(k): int(v) for k, v in per_win.items()}, overlap=overlap)


# ----------------------------------------------------------------------------- S_m and bases
def robustness_svd(shapes, tol=NATURAL_TOL):
    """paper 1 robustness matrix: S = shapes.T (n, p), full SVD, normalized singular values,
    natural rank = max(1, #(sigma_j / sigma_1 > tol)).  Returns (U (n, n), sv_norm (min(n,p),),
    natural_rank)."""
    S = np.asarray(shapes, float).T
    U, sv, _ = np.linalg.svd(S)
    svn = sv / sv[0]
    r = max(1, int(np.sum(svn > tol)))
    return U, svn, r


def single_basis(U, P):
    """Matched-dimension basis of one resonance: the leading P left singular vectors."""
    return U[:, :P].copy()


def union_natural(per_res, keep=KEEP_TOL):
    """paper 1 free_gcvd.robust_basis: union of the per-resonance natural spans, QR, keep
    |R_jj| > keep * max |R_jj|.  per_res: list of (U, sv_norm, natural_rank)."""
    B = np.hstack([U[:, :r] for U, sv, r in per_res])
    Q, R = np.linalg.qr(B)
    d = np.abs(np.diag(R))
    kp = d > keep * d.max()
    return Q[:, kp]


def union_basis(per_res, freqs, P, keep=KEEP_TOL):
    """Declared truncation of a multi-master union to P directions (Addendum 02): candidate
    directions (resonance i, index j) are ordered by sigma^i_j / sigma^i_1 descending, ties
    broken by resonance frequency ascending, then by j; Gram-Schmidt (twice) in that order,
    a direction is dropped when its remainder is <= keep of its norm; the first P kept.
    per_res: list of (U, sv_norm, natural_rank); freqs: resonance frequency per entry.
    Returns (basis (n, P'), order list of (i, j, sv_norm))."""
    cand = []
    for i, (U, sv, r) in enumerate(per_res):
        for j in range(U.shape[1]):
            s = float(sv[j]) if j < len(sv) else 0.0
            cand.append((-s, float(freqs[i]), j, i))
    cand.sort()
    cols, order = [], []
    for negs, f, j, i in cand:
        v = per_res[i][0][:, j].copy()
        u = v.copy()
        for _ in range(2):
            for q in cols:
                u = u - (q @ u) * q
        if np.linalg.norm(u) > keep * np.linalg.norm(v):
            cols.append(u / np.linalg.norm(u)); order.append((i, j, -negs))
        if len(cols) == P:
            break
    return np.column_stack(cols), order


def principal_angles_deg(A, B):
    """Principal angles (degrees, ascending) between span(A) and span(B); min(dim) angles.
    Accurate at small angles: theta = atan2(sin, cos) with the sines from the residual
    (I - Qa Qa^T) Qb of the smaller subspace (Bjorck and Golub 1973)."""
    Qa = np.linalg.qr(np.asarray(A, float).reshape(len(A), -1))[0]
    Qb = np.linalg.qr(np.asarray(B, float).reshape(len(B), -1))[0]
    if Qb.shape[1] > Qa.shape[1]:
        Qa, Qb = Qb, Qa
    c = np.sort(np.clip(np.linalg.svd(Qa.T @ Qb, compute_uv=False), 0, 1))[::-1]
    s = np.sort(np.clip(np.linalg.svd(Qb - Qa @ (Qa.T @ Qb), compute_uv=False), 0, 1))
    k = Qb.shape[1]
    return np.degrees(np.arctan2(s[:k], c[:k]))


def escape(v, B):
    """|| v - Q Q^T v || / || v || for Q an orthonormal basis of span(B)."""
    v = np.asarray(v, float)
    Q = np.linalg.qr(np.asarray(B, float))[0]
    return float(np.linalg.norm(v - Q @ (Q.T @ v)) / max(np.linalg.norm(v), 1e-300))


# ----------------------------------------------------------------------------- driver
def identify(disp, vel, acc, lin_modes, masters, n_windows=16, decompose=None, edges=None,
             rank=None):
    """Full lab-procedure identification on one free-decay record (channel coordinates).

    lin_modes: (n, K) reference shapes of the last window in channel coordinates (columns,
    any scale), ALREADY in the declared claim order (reference_order: masters first);
    masters: the column indices of lin_modes that are the resonances under study (with the
    declared order these are 0 .. d-1).  Returns dict with per-master S_m data, both arms."""
    n = disp.shape[1]
    if edges is None:
        edges = equal_edges(disp.shape[0], n_windows)
    if decompose is None:
        if rank is None:
            rank, ranks = min_numerical_rank(disp, vel, edges)
        else:
            ranks = None
        decompose = toolbox_decomposition(rank)
    else:
        ranks = None
    wins = decompose_windows(disp, vel, acc, edges, decompose)
    L = np.asarray(lin_modes, float)
    L = L / np.linalg.norm(L, axis=0)
    tr = track(wins, L)
    out = dict(rank=rank, window_ranks=ranks, wins=wins, track=tr, masters={})
    for m in masters:
        S3, w3 = sm3_shapes(tr, m)
        U3, sv3, r3 = robustness_svd(S3)
        mem = sm1_members(wins, tr, m)
        U1, sv1, r1 = robustness_svd(mem["shapes"])
        out["masters"][m] = dict(S3=S3, w3=w3, U3=U3, sv3=sv3, r3=r3, mem1=mem, U1=U1, sv1=sv1, r1=r1,
                                 wn=tr["wn"][:, m].copy())
    return out
