import numpy as np
import analysis_numeric as an
EV_KINDS=('fold','PD','NS')
TOL_LNA=.05
TOL_OM=.01
TOL_ANG=.02
MERGE_TOL=.001
STATE_TOL=.5
OCC_TOL=.15
POINTWISE_TIE_FLOOR=1e-3
def cls(r):
    t = r["type"]
    if t == "P1":
        return ("P", 1)
    if t.startswith("P") and t[1:].isdigit():
        k = int(t[1:])
        return ("P", k) if k <= 7 else "APLP"
    if t == "QP":
        return "APLP"
    return t

def merge_events(evs, pkey):
    evs = sorted(evs, key=lambda e: e[pkey])
    out = []
    for e in evs:
        if e["kind"] not in EV_KINDS:
            continue
        dup = [o for o in out if o["kind"] == e["kind"] and abs(np.log(o[pkey] / e[pkey])) <= MERGE_TOL]
        if dup:
            continue
        out.append(e)
    return out

def crossing_angle(br, e):
    """Addendum 01: angle/2pi of the multiplier pair that actually crosses the unit circle at an
    NS event, folded to [0, 0.5]: the complex multipliers outside the unit circle at the bracket
    end where they are outside (the gate's angle readout takes the largest-modulus pair, which
    can be a different, weakly damped pair sitting just inside the circle)."""
    i = e.get("i")
    MU = br.get("mult")
    if i is None or MU is None or i + 1 >= len(MU):
        return None

    def n_out(mu):
        return int(np.sum(np.abs(np.asarray(mu)) > 1.0))

    def cplx_out(mu):
        mu = np.asarray(mu)
        sel = (np.abs(mu.imag) > 1e-7 * np.maximum(1.0, np.abs(mu))) & (np.abs(mu) > 1.0)
        th = np.abs(np.angle(mu[sel])) / (2 * np.pi)
        return np.minimum(th % 1.0, 1.0 - th % 1.0)
    if n_out(MU[i]) == n_out(MU[i + 1]):
        # no multiplier crosses the unit circle inside the bracket: two multipliers already
        # outside merge into (or split from) a complex pair; not a Neimark-Sacker bifurcation
        return "collision"
    for x, y in ((i + 1, i), (i, i + 1)):
        ox, oy = cplx_out(MU[x]), cplx_out(MU[y])
        new = [t for t in ox if not np.any(np.abs(oy - t) < 0.01)]
        if new:
            return float(new[0])
    return None

def events_of(branches, lo, hi, pkey):
    evs = []
    for tag, br in branches:
        if not isinstance(br, dict) or "events" not in br:
            continue
        for e in br["events"]:
            if lo <= e[pkey] <= hi:
                ee = dict(e, branch=tag)
                if e["kind"] == "NS":
                    ac = crossing_angle(br, e)
                    if ac == "collision":
                        # Addendum 01: no multiplier crosses the unit circle in the bracket;
                        # not a Neimark-Sacker bifurcation, not scored
                        continue
                    ee["angle_cross"] = ac
                evs.append(ee)
    return merge_events(evs, pkey)

def match_events(full_ev, red_ev, pkey, freq_part):
    used = set(); rows = []
    for a in full_ev:
        best = None
        for i, b in enumerate(red_ev):
            if i in used or b["kind"] != a["kind"]:
                continue
            d = abs(b[pkey] - a[pkey]) / abs(a[pkey]) if freq_part else abs(np.log(b[pkey] / a[pkey]))
            if d > (TOL_OM if freq_part else TOL_LNA):
                continue
            if a["kind"] == "NS":
                # Addendum 01: compare the folded crossing-pair angles
                aa, bb = a.get("angle_cross"), b.get("angle_cross")
                if aa is not None and bb is not None and abs(aa - bb) > TOL_ANG:
                    continue
            if best is None or d < best[1]:
                best = (i, d)
        if best is not None:
            used.add(best[0])
        rows.append(dict(kind=a["kind"], p_full=float(a[pkey]),
                         p_red=float(red_ev[best[0]][pkey]) if best else None,
                         err=float(best[1]) if best else None))
    spurious = [b for i, b in enumerate(red_ev) if i not in used]
    return rows, spurious

def nearest_group(groups, rec_red, typ_cls):
    s = np.array(an.signature(rec_red))
    best = None
    for gi, g in enumerate(groups):
        if cls(dict(type=g["type"])) != typ_cls:
            continue
        d = float(np.max(np.abs(s - g["sig"])))
        if best is None or d < best[1]:
            best = (gi, d)
    return best

def record_score(name, ref, rf, rr):
    cf = cls(rf)
    if cf == "UND":
        return None, "full UND"
    cr = cls(rr)
    if cr == "DIV":
        return 0.0, "reduced DIV"
    if isinstance(cf, tuple):
        if cr != cf:
            return 0.0, "class %s vs %s" % (cr, cf)
        groups = ref["groups"].get(rf["j"], [])
        gf = [gi for gi, g in enumerate(groups) if rf["ic"] in g["ics"]]
        nb = nearest_group(groups, rr, cf)
        if not gf or nb is None:
            return 0.0, "no group"
        if nb[0] != gf[0]:
            return 0.0, "other branch"
        d = state_distance(rf, rr, ref["x_ref"], cf[1])
        if d is None or d > STATE_TOL:
            return 0.0, "no full counterpart (state distance %s)" % (None if d is None else "%.3g" % d)
        return 1.0, "match"
    if cf in ("APLP", "CH"):
        if cr == cf:
            if name == "S4" and cf == "CH":
                nn = len(rf["strobe_last"]) // 2
                of = float(np.mean(np.asarray(rf["strobe_states"], float)[:, nn - 1] > 0)) \
                    if "strobe_states" in rf else None
                orr = rr.get("occupancy_pos")
                if of is not None and orr is not None and abs(of - orr) > OCC_TOL:
                    return 0.5, "CH occupancy %.2f vs %.2f" % (orr, of)
            return 1.0, "match"
        if cr == "UND":
            return 0.5, "reduced UND"
        return 0.0, "class %s vs %s" % (cr, cf)
    return 0.0, "class %s vs %s" % (cr, cf)

def state_distance(rf, rr, x_ref, k=1):
    """RMS over the last k forcing periods (32 samples each) of ||x_red - x_full|| divided by
    RMS ||x_full - x_ref||, minimized over the k cyclic strobe-phase shifts of the reduced orbit."""
    if "dense_states" not in rf or "dense_states" not in rr:
        return None
    n = len(x_ref)
    m = 32 * k
    Df = np.asarray(rf["dense_states"], float)[-m:, :n]
    Dr = np.asarray(rr["dense_states"], float)[-m:, :n]
    if Df.shape[0] < m or Dr.shape[0] < m:
        return None
    den = np.sqrt(np.mean(np.sum((Df - x_ref) ** 2, 1)))
    best = np.inf
    for sh in range(k):
        Ds = np.roll(Dr, 32 * sh, axis=0)
        best = min(best, np.sqrt(np.mean(np.sum((Ds - Df) ** 2, 1))))
    return float(best / max(den, 1e-300))

def pointwise_error(rf, rr, full):
    n = full.n
    Df = np.asarray(rf["dense_states"], float)[-32:, :n]
    Dr = np.asarray(rr["dense_states"], float)[-32:, :n]
    num = np.sqrt(np.mean(np.sum((Dr - Df) ** 2, 1)))
    den = np.sqrt(np.mean(np.sum((Df - full.x_ref) ** 2, 1)))
    return float(num / max(den, 1e-300))

def band_tau(tn, tc):
    d = tn - tc
    if d >= 0.10:
        return "WIN"
    if d <= -0.10:
        return "LOSS"
    if abs(d) <= 0.05:
        return "TIE"
    return "marginal"

def band_events(nn, ncmp, nfull):
    if nfull == 0:
        return "not scored"
    k = max(1, int(np.ceil(0.2 * nfull)))
    d = nn - ncmp
    if d >= k:
        return "WIN"
    if d <= -k:
        return "LOSS"
    if d == 0:
        return "TIE"
    return "marginal"

def band_pointwise(sn, scmp):
    common = sorted(set(sn["pointwise"]) & set(scmp["pointwise"]))
    if len(common) < 5:
        return "not scored", None, len(common)
    en = np.median([sn["pointwise"][k] for k in common])
    ec = np.median([scmp["pointwise"][k] for k in common])
    if en < POINTWISE_TIE_FLOOR and ec < POINTWISE_TIE_FLOOR:
        return "TIE", 1.0, len(common)
    R = en / max(ec, 1e-300)
    if R <= 0.5:
        return "WIN", R, len(common)
    if R >= 2.0:
        return "LOSS", R, len(common)
    if 0.8 <= R <= 1.25:
        return "TIE", R, len(common)
    return "marginal", R, len(common)

def combine(labels):
    L = [l for l in labels if l != "not scored"]
    w, lo, t = L.count("WIN"), L.count("LOSS"), L.count("TIE")
    if not L:
        return "not scored"
    if w and lo:
        return "mixed"
    if w >= 2 or (w == 1 and t == len(L) - 1):
        return "WIN"
    if lo >= 2 or (lo == 1 and t == len(L) - 1):
        return "LOSS"
    if t == len(L):
        return "TIE"
    if w or lo:
        return "WIN-leaning" if w else "LOSS-leaning"
    return "marginal"

def verdict(sn, scmp):
    bt = band_tau(sn["tau"], scmp["tau"])
    be = band_events(sn["n_events_matched"], scmp["n_events_matched"], sn["n_events_full"])
    bp, R, nc = band_pointwise(sn, scmp)
    return dict(type=bt, events=be, pointwise=bp, R=R, n_common=nc, overall=combine([bt, be, bp]))
