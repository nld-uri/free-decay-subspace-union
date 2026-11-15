import numpy as np
APER=('QP','CH')
def type_class(t):
    if t == "P1":
        return "P1"
    if t.startswith("P"):
        return "Pk"
    return t

def records_by_point(cen):
    by = {}
    for r in cen["records"]:
        by.setdefault(r["j"], []).append(r)
    return by

def signature(r):
    sx = np.asarray(r.get("strobe_x", [np.nan]))
    return float(np.nanmean(sx)), float(np.nanstd(sx)), float(np.nanmin(sx)), float(np.nanmax(sx))

def cluster_point(recs, scale):
    """Distinct attractors among the records of one grid point.  Two records are the same
    attractor when they share the type class and their strobe-coordinate signature
    (mean, std, min, max) agrees within 2 % of the sweep scale (5 % for aperiodic)."""
    groups = []
    for r in recs:
        if r["type"] == "DIV":
            continue
        s = np.array(signature(r))
        placed = False
        for g in groups:
            if type_class(g["type"]) != type_class(r["type"]):
                continue
            tol = (0.05 if r["type"] in APER + ("UND",) else 0.02) * scale
            if np.all(np.abs(s - g["sig"]) <= tol):
                g["ics"].append(r["ic"]); placed = True
                break
        if not placed:
            groups.append(dict(type=r["type"], sig=s, ics=[r["ic"]], rec=r))
    return groups

def census_table(cen):
    by = records_by_point(cen)
    grid = cen["spec"]["grid"]
    allx = np.concatenate([np.asarray(r["strobe_x"]) for r in cen["records"] if "strobe_x" in r])
    scale = float(np.nanpercentile(allx, 99.5) - np.nanpercentile(allx, 0.5)) or 1.0
    rows = []
    for j, p in enumerate(grid):
        gs = cluster_point(by.get(j, []), scale)
        rows.append(dict(j=j, p=p, attractors=[dict(type=g["type"], ics=g["ics"],
                                                   mean=g["sig"][0], std=g["sig"][1],
                                                   lyap=(g["rec"].get("lyap") or [None])[0],
                                                   cross=g["rec"].get("cross_well"))
                                              for g in gs]))
    return rows, scale
