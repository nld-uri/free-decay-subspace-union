"""Driver: the study's continuation stages for U12a/MT12/MD12/POD12, in the study's order.
Runs inside the study working tree STUDY_ROOT (engine.RUN); existing results there are resumed, not overwritten."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths as PT
sys.path.insert(0, str(PT.ENGINE_CODE))
import engine as e, continuation as c, extend_endpoint_seeds as ex, recover_periodic_guesses as rp, audit_events as au
import json, time, pickle
from concurrent.futures import ProcessPoolExecutor
GAP=[49]
def pipeline(unit):
    (e.RUN/'logs').mkdir(parents=True, exist_ok=True)
    log=lambda s: open(e.RUN/'logs'/f'drive12_{unit}.log','a').write(time.strftime('%m-%d %H:%M:%S ')+s+'\n')
    e.gc.wait_for_load(12.0)
    if not (e.RUN/'results/continuation'/unit/'continuation.pkl').exists(): log('main+seeds start'); log(json.dumps(c.unit_continuation(unit),default=str)[:400])
    log('endpoint '+json.dumps(ex.extend(unit,50),default=str))
    gd=(e.RUN/'gap_seed_addendum.sha256').read_text().strip()
    for j in GAP: log(f'gap{j} '+json.dumps(ex.extend(unit,j,gd),default=str))
    log('recover '+json.dumps(rp.recover(unit),default=str))
    r=au.audit(unit); log('audit '+json.dumps(r,default=str)); return r
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool: print(list(pool.map(pipeline,['U12a','MD12','MT12','POD12'])),flush=True)
