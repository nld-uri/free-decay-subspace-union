"""Checks before any scored amplitude (A >= 50 is never run here)."""
import sys; import ssm_census as C; import numpy as np, pickle, time
import score_numeric as sc
gc = C.gc; E = C.E; full, _ = E.model('FULL')
for u in sys.argv[1:]:
    S = C.model(u); rng = np.random.default_rng(0)
    # reduced field against a direct evaluation of the exported coefficients
    print(u, 'M', S.n, 'monomials', S.par.size, 'conj-symmetry err %.1e' % S.sym_err, 'forced master pairs in R1', int((np.abs(S.F).max(1) > 0).sum()))
    # invariance residual of the unforced map: B DW R - A W - F(W), relative, at physical size s of the spring stretch
    for s in (1e-3, 1e-2, 1e-1, 1.0):
        e = []
        for _ in range(5):
            y = rng.standard_normal(2 * S.n); y *= s / max(abs(S.lift(y * 1e-6, 0., 0.)[0, 28]) * 1e6, 1e-12); h = 1e-5 * np.linalg.norm(y)
            d = S.rhs(0, y, 0., E.OM); dn = np.linalg.norm(d); dz = (S.lift(y + h * d / dn, 0., 0.) - S.lift(y - h * d / dn, 0., 0.))[0] * dn / (2 * h)
            z = S.lift(y, 0., 0.)[0]; f = full.rhs(0., z, 0., E.OM); e.append(np.linalg.norm(dz - f) / np.linalg.norm(f))
        print('   invariance residual, linear spring stretch %g: median %.2e' % (s, np.median(e)))
    for j in (0, 10, 20, 26, 30):
        t = time.time(); r, _ = C.census_record(S, 'rest', j, C.initial(S, 'rest', j)); rf = pickle.load(open(C.ST / f'results/census/FULL/rest_{j:02d}.pkl', 'rb'))['record']
        d = sc.state_distance(rf, r, np.zeros(40)) if 'dense_states' in r else None
        print('   j %d A %.3g full %s ssm %s state distance %s  %.1f s' % (j, E.GRID[j], rf['type'], r['type'], None if d is None else '%.4f' % d, time.time() - t), r.get('div_period', ''), flush=True)
