"""Continuation pipeline of the study (main trace and seeds, endpoint and gap seeds, recovery, event audit) for the
explicit-shape bases (internal names KRY12b = modes 1-9 + three shapes, KRY12a = modes 1-10 + two shapes), run inside shadow_apriori."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import sys, os, json, time, pickle
from pathlib import Path
H = PT.PB / 'apriori_comparator_2026-11-16'; PT.STUDY = PT.w(H / 'shadow_apriori'); sys.path.insert(0, str(PT.ENGINE_CODE))   # engine runs in the work tree built by setup_shadow*.py
import engine as e, continuation as c, extend_endpoint_seeds as ex, recover_periodic_guesses as rp, audit_events as au
from concurrent.futures import ProcessPoolExecutor
def pipeline(unit):
    log = lambda s: open(e.RUN / 'logs' / f'drive_{unit}.log', 'a').write(time.strftime('%m-%d %H:%M:%S ') + s + '\n')
    if not (e.RUN / 'results/continuation' / unit / 'continuation.pkl').exists(): log('main+seeds start'); log(json.dumps(c.unit_continuation(unit), default=str)[:400])
    log('endpoint ' + json.dumps(ex.extend(unit, 50), default=str))
    gd = (e.RUN / 'gap_seed_addendum.sha256').read_text().strip()
    log('gap49 ' + json.dumps(ex.extend(unit, 49, gd), default=str))
    log('recover ' + json.dumps(rp.recover(unit), default=str))
    r = au.audit(unit); log('audit ' + json.dumps(r, default=str)); return unit, str(r)[:300]
if __name__ == '__main__':
    assert e.RUN.name == 'shadow_apriori'
    with ProcessPoolExecutor(max_workers=2) as pool: print(list(pool.map(pipeline, ['KRY12b', 'KRY12a'])), flush=True)
