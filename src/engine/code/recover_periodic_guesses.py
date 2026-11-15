"""Retry unresolved P1 seeds using recorded own-model subharmonic cycles.
Phase averages are guesses only; no parent-bifurcation relationship is asserted.
Primary census records, bases, dimensions and scoring rules are unchanged.
"""
import engine as e
import continuation as c
import orbit_matching_numeric as om
import extend_endpoint_seeds as ex
import numpy as np,pickle,json,time,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed

def recover(unit):
 path=e.RUN/'results/continuation'/unit/'continuation.pkl';d=pickle.load(open(path,'rb'));digest=(e.RUN/'periodic_guess_addendum.sha256').read_text().strip()
 if d.get('periodic_guess_addendum_hash')==digest:return {'unit':unit,'cached':True}
 archive=e.RUN/'releases/pre_periodic_guess_recovery'/unit;archive.mkdir(parents=True,exist_ok=True)
 if not (archive/'continuation.pkl').exists():e.save(archive/'continuation.pkl',d)
 todo=[r['j'] for r in d['seed_notes'] if r['outcome']=='projected_seed_shooting_failed']
 if d.get('endpoint_seed_notes',{}).get('outcome')=='no_corrected_endpoint_seed':todo.append(50)
 todo += [int(j) for j,note in d.get('gap_seed_notes',{}).items() if note['outcome']=='no_corrected_endpoint_seed']
 s,Q=e.model(unit);T=2*np.pi/e.OM;notes=[]
 for j in sorted(set(todo)):
  A=e.GRID[j];accepted=[]
  for ic in ['up','down']:
   rec=pickle.load(open(e.RUN/'results/census'/unit/f'{ic}_{j:02d}.pkl','rb'))['record'];row={'j':j,'A':A,'history':ic,'observed_type':rec['type'],'attempts':[]}
   if not (rec['type'].startswith('P') and rec['type'][1:].isdigit() and int(rec['type'][1:])>1):row['outcome']='no_subharmonic_cycle_available';notes.append(row);continue
   k=int(rec['type'][1:]);Y,info=e.gc.integrate(s,rec['z_end_red'],0,np.arange(k)*T,A,e.OM,rtol=1e-11,atol=1e-13)
   if info['status']!=0:row['outcome']='cycle_sampling_failed';notes.append(row);continue
   guesses=[('cycle_phase_average',np.mean(Y,axis=0))]+[(f'cycle_state_{i}',y) for i,y in enumerate(Y)];corrected=None
   for source,guess in guesses:
    sh=e.gc.shoot(s,guess,A,e.OM,k=1,maxit=30,tol=1e-12,rtol=2e-12,atol=2e-14);row['attempts'].append({'guess':source,'converged':bool(sh['converged']),'residual':float(sh['res']) if np.isfinite(sh['res']) else None})
    if sh['converged']:corrected=sh;row['accepted_guess']=source;break
   if corrected is None:row['outcome']='P1_shooting_unresolved';notes.append(row);continue
   z=corrected['z0'];row['stable']=bool(max(abs(corrected['mult']))<1);row['mult_max']=float(max(abs(corrected['mult'])))
   if any(om.same_state(z,zz)[0] for zz in accepted):row['outcome']='duplicate_recovered_seed';notes.append(row);continue
   accepted.append(z);du=c.duplicate_seed(s,z,A,d['branches'])
   if du['same_orbit']:row.update(outcome='duplicate_of_existing_trace',matching=du);notes.append(row);continue
   labels=[]
   for direction,target in [(+1,max(e.GRID)),(-1,.08)]:
    label=f'phaseavg{j}_{ic}'+('_up' if direction>0 else '_down');br=c.trace(unit,s,Q,label,z,A,direction,target,existing_branches=d['branches']);d['branches'].append(br);labels.append(label)
    if br.get('termination')=='returned_to_seed_orbit':break
   row.update(outcome='new_corrected_P1_traced',traces=labels);notes.append(row);e.log({'event':'PERIODIC_GUESS_RECOVERY','unit':unit,'j':j,'history':ic,'outcome':row['outcome']})
 d['periodic_guess_recovery']=notes;d['periodic_guess_addendum_hash']=digest;e.save(path,d);c.jsonwrite(path.parent/'periodic_guess_recovery.json',notes);return {'unit':unit,'branches':len(d['branches']),'recovered_traces':sum(r.get('outcome')=='new_corrected_P1_traced' for r in notes),'unresolved_shooting':sum(r.get('outcome')=='P1_shooting_unresolved' for r in notes)}

if __name__=='__main__':
 import study_lock
 _writer_lock=study_lock.acquire()
 p=e.RUN/'periodic_guess_addendum.json'
 if not p.exists():
  p.write_text(json.dumps({'time':time.strftime('%Y-%m-%d %H:%M:%S'),'reason':'P1-only fallback omits a valid numerical initial-guess source when the own-model census is subharmonic.','rule':'For unresolved projected P1 seeds at the already selected amplitudes, sample the own-model up/down periodic Pk cycle at fixed forcing phase. Try its phase average, then its cycle states in order. Accept only converged k=1 shooting solutions. Deduplicate, then trace unmatched roots using the same limits and numerical joins. No parent-bifurcation relationship is assumed.','unchanged':'No new seed amplitude, primary census record, basis, dimension or score threshold.'},indent=2));(e.RUN/'periodic_guess_addendum.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'\n')
 done=[];failed=[]
 with ProcessPoolExecutor(max_workers=3,initializer=ex.priority) as pool:
  futures={pool.submit(recover,u):u for u in e.PLAN['units']}
  for f in as_completed(futures):
   try:r=f.result();done.append(r);e.log({'event':'PERIODIC_GUESS_UNIT_DONE',**r})
   except Exception as err:failed.append({'unit':futures[f],'error':repr(err)});e.log({'event':'PERIODIC_GUESS_FAILED','unit':futures[f],'error':repr(err)})
   c.jsonwrite(e.RUN/'periodic_guess_status.json',{'done':done,'failed':failed})
 if failed:raise RuntimeError(failed)
