"""Fill reference-amplitude gaps using periodic-census grid points as P1 guesses.
Selection depends only on FULL coverage, never reduced-model accuracy.
No new primary census amplitude or score threshold is introduced.
"""
import engine as e
import continuation as c
import extend_endpoint_seeds as ex
import numpy as np,pickle,json,time,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed

def intervals(branches):
 ranges=sorted((max(min(e.GRID),float(min(b['A']))),min(max(e.GRID),float(max(b['A'])))) for b in branches if 'A' in b);merged=[]
 for a,b in ranges:
  if a>b:continue
  if merged and a<=merged[-1][1]*(1+1e-10):merged[-1][1]=max(merged[-1][1],b)
  else:merged.append([a,b])
 gaps=[];left=min(e.GRID)
 for a,b in merged:
  if a>left*(1+1e-8):gaps.append([left,a])
  left=max(left,b)
 if left<max(e.GRID)*(1-1e-8):gaps.append([left,max(e.GRID)])
 return merged,gaps

if __name__=='__main__':
 import study_lock
 _writer_lock=study_lock.acquire()
 p=e.RUN/'gap_seed_addendum.json'
 if not p.exists():
  p.write_text(json.dumps({'time':time.strftime('%Y-%m-%d %H:%M:%S'),'reason':'Endpoint continuation leaves an uncovered reference interval between the lower main family and the endpoint family.','selection_rule':'Choose the highest not-yet-attempted original census-grid amplitude strictly inside a FULL coverage gap, requiring a periodic full-model rest record. Form a phase-average P1 shooting guess, then try each cycle state. Apply each corrected FULL root at that same amplitude to every reduced model. Recompute FULL gaps after all models finish; stop when no eligible unattempted grid point lies in a gap.','unchanged':'Primary census grid/data, bases/dimensions, integration tolerances, step limits and score rules. Numerical joins use the endpoint addendum criteria; failures and any remaining gaps are reported.'},indent=2));(e.RUN/'gap_seed_addendum.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'\n')
 digest=(e.RUN/'gap_seed_addendum.sha256').read_text().strip();status={'selected':[],'rounds':[]};old=e.RUN/'gap_seed_status.json'
 if old.exists():status=json.load(open(old))
 cen=pickle.load(open(e.RUN/'results/census/FULL/rest_00.pkl','rb')) # Confirm the completed census tree is present.
 while True:
  full=pickle.load(open(e.RUN/'results/continuation/FULL/continuation.pkl','rb'));covered,gaps=intervals(full['branches']);eligible=[]
  completed={r['j'] for r in status['rounds'] if not r['failed'] and len(r['done'])==len(e.PLAN['units'])};unfinished=[j for j in status['selected'] if j not in completed]
  for j,A in enumerate(e.GRID):
   if j in status['selected'] or not any(a<A<b for a,b in gaps):continue
   r=pickle.load(open(e.RUN/'results/census/FULL'/f'rest_{j:02d}.pkl','rb'))['record']
   if r['type'].startswith('P') and r['type'][1:].isdigit():eligible.append(j)
  if not eligible and not unfinished:break
  j=max(unfinished) if unfinished else max(eligible)
  if j not in status['selected']:status['selected'].append(j)
  c.jsonwrite(old,status);ex.prepare_reference(j);results=[];failed=[]
  with ProcessPoolExecutor(max_workers=3,initializer=ex.priority) as pool:
   futures={pool.submit(ex.extend,u,j,digest):u for u in e.PLAN['units']}
   for f in as_completed(futures):
    try:result=f.result();results.append(result);e.log({'event':'GAP_SEED_DONE',**result})
    except Exception as err:failed.append({'unit':futures[f],'error':repr(err)});e.log({'event':'GAP_SEED_FAILED','unit':futures[f],'error':repr(err)})
  status['rounds'].append({'j':j,'A':e.GRID[j],'done':results,'failed':failed});c.jsonwrite(old,status)
  if failed:raise RuntimeError(failed)
 status.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'),FULL_covered_intervals=covered,FULL_remaining_gaps=gaps);c.jsonwrite(old,status)
