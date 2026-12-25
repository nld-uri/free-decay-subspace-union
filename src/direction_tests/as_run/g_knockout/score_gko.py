"""Scores census records of the g knock-out / placebo track with the frozen study rules.
Imports the unchanged engine copy (engine.py, analyze_results.py, score_numeric.py) and reuses the
rows_of/summ logic of sod_comparator_2026-11-15/code/score_new_units.py verbatim (copied below).
Usage: python score_gko.py OUT_CSV unit=dir [unit=dir ...]
Writes one row per scored record (basis, j, ic, A, full type, reduced type, score, err, why, wall)."""
import sys, pickle, csv, numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
ST = HERE.parent / 'engine_copy/full_revised_study'
sys.path.insert(0, str(ST / 'code')); import engine as E; import analyze_results as AR; import score_numeric as sc
full, _ = E.model('FULL'); cenF = AR.census('FULL'); ref = AR.reference(cenF, [])
# --- verbatim from score_new_units.py ---
def load(d): return {(r['j'], r['ic']): r for r in (pickle.load(open(p, 'rb'))['record'] for p in sorted(Path(d).glob('*.pkl')))}
def rows_of(red):
    rows = []
    for rf in cenF['records']:
        rr = red.get((rf['j'], rf['ic']))
        if rr is None: continue
        s, why = sc.record_score('S5', ref, rf, rr)
        e = sc.pointwise_error(rf, rr, full) if (s == 1. and sc.cls(rf) == ('P', 1)) else None
        rows.append(dict(j=rf['j'], ic=rf['ic'], A=rf['A'], full=rf['type'], red=rr['type'], score=s, err=e, why=why))
    return rows
# ---
if __name__ == '__main__':
    out = sys.argv[1]; specs = [a.split('=', 1) for a in sys.argv[2:]]
    with open(out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['basis', 'j', 'ic', 'A', 'full_type', 'rom_type', 'score', 'p1_err', 'why', 'wall_s', 'type_orig', 'lyap_max', 'source_dir'])
        for unit, d in specs:
            red = load(d); rows = rows_of(red)
            for r in rows:
                rr = red[(r['j'], r['ic'])]; ly = rr.get('lyap'); lm = float(np.max(ly)) if ly is not None and np.size(ly) else ''
                w.writerow([unit, r['j'], r['ic'], repr(float(r['A'])), r['full'], r['red'], '' if r['score'] is None else r['score'], '' if r['err'] is None else repr(float(r['err'])),
                            r['why'], round(float(rr.get('wall', np.nan)), 3), rr.get('type_orig', ''), lm, d])
            print(unit, len(red), len(rows), flush=True)
