"""Stores the two diagnostics quoted beside the counts: (1) relative invariance residual of the unforced map at a given linear spring
displacement (median and range over 25 seeded random directions; same formula as check_model.py); (2) largest |x_29| of the full chain
in the 85 records, and the forcing period at which runs with A >= 50 diverged. Writes scores/diagnostics.json."""
import json, glob, pickle, ssm_census as C, numpy as np
full, _ = C.E.model('FULL'); out = {'residual': {}, 'n_directions': 25}
for u in ('S24_m1to12_o3', 'S24_m1to12_o3_graph'):
    S = C.model(u); rng = np.random.default_rng(0); Y = rng.standard_normal((25, 2 * S.n)); out['residual'][u] = {}
    for s in (.01, .1, .3, 1.):
        e = []
        for y in Y:
            y = y * s / (abs(S.lift(y * 1e-6, 0., 0.)[0, 28]) * 1e6); h = 1e-5 * np.linalg.norm(y); d = S.rhs(0, y, 0., C.E.OM); dn = np.linalg.norm(d)
            dz = (S.lift(y + h * d / dn, 0., 0.) - S.lift(y - h * d / dn, 0., 0.))[0] * dn / (2 * h); f = full.rhs(0., S.lift(y, 0., 0.)[0], 0., C.E.OM)
            e.append(np.linalg.norm(dz - f) / np.linalg.norm(f))
        out['residual'][u][str(s)] = [float(np.median(e)), float(min(e)), float(max(e))]
    r = [pickle.load(open(p, 'rb'))['record'] for p in glob.glob(str(C.H / f'census/{u}/*.pkl'))]
    F = {(x['j'], x['ic']) for x in (pickle.load(open(p, 'rb'))['record'] for p in glob.glob(str(C.ST / 'results/census/FULL/*.pkl'))) if x['A'] >= 50 and x['type'][1:].isdigit()}
    dv = [x['div_period'] for x in r if x['type'] == 'DIV' and (x['j'], x['ic']) in F]; out.setdefault('div_period_max', {})[u] = max(dv); out.setdefault('n_div', {})[u] = len(dv)
R = [pickle.load(open(p, 'rb'))['record'] for p in glob.glob(str(C.ST / 'results/census/FULL/*.pkl'))]
m = [float(np.abs(r['dense_x']).max()) for r in R if r['A'] >= 50 and r['type'][1:].isdigit()]; out.update(x29_min=min(m), x29_max=max(m), n_records=len(m))
json.dump(out, open(C.PT.out('ssm_comparator', 'scores') / 'diagnostics.json', 'w'), indent=1); print(json.dumps(out, indent=1))
