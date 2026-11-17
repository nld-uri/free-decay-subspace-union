"""Scores the transfer censuses against the full-model census at the same forcing frequency, with the original rules."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, pickle, json, numpy as np
from pathlib import Path
H = PT.PB / 'sod_comparator_2026-11-15'; PB = PT.PB; ST = PB / 'fix_exploration_2026-11-10/full_revised_study'
sys.path.insert(0, str(PT.ENGINE_CODE)); import engine as E; import analyze_results as AR; import score_numeric as sc
PR = json.load(open(H / 'transfer_protocol.json')); full, _ = E.model('FULL')
def recs(d): return [pickle.load(open(p, 'rb'))['record'] for p in sorted(Path(d).glob('*.pkl'))]
out = {}
for tag, om in PR['frequencies'].items():
    F = recs(H / 'transfer' / tag / 'FULL'); assert len(F) == 255 and all(abs(r['Om'] - om) < 1e-15 for r in F), (tag, len(F))
    cen = {'records': F, 'spec': {'grid': E.GRID}}; ref = AR.reference(cen, []); o = {'full_types': {}}
    for r in F: o['full_types'][r['type']] = o['full_types'].get(r['type'], 0) + 1
    for u in PR['units'][1:]:
        red = {(r['j'], r['ic']): r for r in recs(H / 'transfer' / tag / u)}; assert len(red) == 255, (tag, u, len(red)); rows = []
        for rf in F:
            rr = red[(rf['j'], rf['ic'])]; s, why = sc.record_score('S5', ref, rf, rr)
            e = sc.pointwise_error(rf, rr, full) if (s == 1. and sc.cls(rf) == ('P', 1)) else None
            rows.append(dict(j=rf['j'], ic=rf['ic'], A=rf['A'], full=rf['type'], red=rr['type'], score=s, err=e))
        Sx = [r['score'] for r in rows if r['score'] is not None]; hp = [r for r in rows if r['A'] >= 50 and r['full'].startswith('P') and r['full'][1:].isdigit()]
        o[u] = dict(tau=float(np.mean(Sx)), n=len(Sx), full_matches=sum(x == 1 for x in Sx), n_fullP_A50=len(hp),
                    aper=sum(r['red'] in ('CH', 'QP', 'UND') for r in hp), ch=sum(r['red'] == 'CH' for r in hp),
                    err={f"{r['j']}_{r['ic']}": r['err'] for r in rows if r['err'] is not None}, rows=rows)
    for u in PR['units'][2:]:
        a, b = o['U12a'], o[u]; c = sorted(set(a['err']) & set(b['err'])); R = float(np.median([a['err'][x] for x in c]) / np.median([b['err'][x] for x in c])) if c else None
        o['pair_' + u] = dict(dtau=a['tau'] - b['tau'], band=sc.band_tau(a['tau'], b['tau']), R=R, Nc=len(c))
    out[tag] = o
    print(tag, 'Om=%.4f' % om, 'full types', o['full_types'])
    for u in PR['units'][1:]: print(f"  {u:6s} tau {o[u]['tau']:.4f} full {o[u]['full_matches']}/{o[u]['n']} aper {o[u]['aper']} (CH {o[u]['ch']}) of {o[u]['n_fullP_A50']}  N_P1 {len(o[u]['err'])}")
    for u in PR['units'][2:]: print('  U12a vs', u, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o['pair_' + u].items()})
json.dump(out, open(PT.w(H / 'transfer_scores.json'), 'w'), default=float)
