"""Range-completion diagnostic at the fixed upper grid endpoint.
Main traces can leave the lower bound before reaching the upper target. This
corrects a P1 seed from a P3 cycle-average guess, without changing any basis,
census, integration tolerance or score threshold. Every attempt is retained.
"""
import engine as e
import continuation as c
import orbit_matching_numeric as om
import numpy as np,pickle,json,hashlib,os,time
from concurrent.futures import ProcessPoolExecutor,as_completed

def priority():os.nice(10)

def prepare_reference(j=50):
 stem='endpoint_reference_root' if j==50 else f'gap_reference_root_{j:02d}'
 path=e.RUN/'results'/f'{stem}.pkl'
 if path.exists():return pickle.load(open(path,'rb'))
 s,Q=e.model('FULL');A=e.GRID[j];r=pickle.load(open(e.RUN/'results/census/FULL'/f'rest_{j:02d}.pkl','rb'))['record'];z=r['z_end_red'];k=int(r.get('period',1));T=2*np.pi/e.OM
 states,info=e.gc.integrate(s,z,0,np.arange(k)*T,A,e.OM,rtol=1e-11,atol=1e-13)
 if info['status']!=0:raise RuntimeError('Endpoint cycle sampling failed')
 guesses=[('cycle_phase_average',np.mean(states,axis=0))]+[(f'cycle_state_{i}',x) for i,x in enumerate(states)];attempts=[];result={'A':A,'j':j,'census_type':r['type'],'source':f'Fresh full-model rest census at j={j}','attempts':attempts,'converged':False}
 for source,guess in guesses:
  sh=e.gc.shoot(s,guess,A,e.OM,k=1,maxit=40,tol=1e-12,rtol=2e-12,atol=2e-14);attempts.append({'guess':source,'converged':bool(sh['converged']),'residual':float(sh['res']) if np.isfinite(sh['res']) else None});e.log({'event':'ENDPOINT_REFERENCE_ATTEMPT',**attempts[-1]})
  if sh['converged']:
   result.update(converged=True,guess=source,z0=sh['z0'],mult=sh['mult'],residual=float(sh['res']),stable=bool(max(abs(sh['mult']))<1),mult_max=float(max(abs(sh['mult']))));break
 e.save(path,result);c.jsonwrite(e.RUN/'results'/f'{stem}.json',{k:v for k,v in result.items() if k not in ['z0','mult']});return result

def extend(unit,j=50,digest=None):
 path=e.RUN/'results/continuation'/unit/'continuation.pkl';d=pickle.load(open(path,'rb'));digest=digest or (e.RUN/'endpoint_seed_addendum.sha256').read_text().strip();key='endpoint_seed_addendum_hash' if j==50 else 'gap_seed_addendum_hashes'
 if (d.get(key) if j==50 else d.get(key,{}).get(str(j)))==digest:return {'unit':unit,'j':j,'cached':True}
 archive=e.RUN/'releases'/('pre_endpoint_seed' if j==50 else f'pre_gap_seed_{j:02d}')/unit;archive.mkdir(parents=True,exist_ok=True)
 if not (archive/'continuation.pkl').exists():e.save(archive/'continuation.pkl',d)
 s,Q=e.model(unit);A=e.GRID[j];reference=prepare_reference(j);notes={'j':j,'A':A,'attempts':[],'roots':[],'reference_census_type':reference['census_type']}
 def store():
  if j==50:d['endpoint_seed_notes']=notes;d['endpoint_seed_addendum_hash']=digest
  else:d.setdefault('gap_seed_notes',{})[str(j)]=notes;d.setdefault('gap_seed_addendum_hashes',{})[str(j)]=digest
  e.save(path,d);c.jsonwrite(path.parent/('endpoint_seed_notes.json' if j==50 else f'gap_seed_{j:02d}_notes.json'),notes)
 if not reference['converged']:
  notes['outcome']='no_reference_period_one_root';store();return {'unit':unit,'j':j,'endpoint_seed_outcome':notes['outcome']}
 sh=e.gc.shoot(s,e.project(Q,reference['z0']),A,e.OM,maxit=30,tol=1e-12,rtol=2e-12,atol=2e-14);notes['attempts'].append({'source':'projected_corrected_FULL_P1','converged':bool(sh['converged']),'residual':float(sh['res']) if np.isfinite(sh['res']) else None});candidates=[]
 if sh['converged']:candidates.append(('projected_FULL',sh['z0']))
 else:
  for ic in ['up','down']:
   own=pickle.load(open(e.RUN/'results/census'/unit/f'{ic}_{j:02d}.pkl','rb'))['record'];attempt={'source':'census_'+ic,'type':own['type']}
   if own['type']=='P1':
    so=e.gc.shoot(s,own['z_end_red'],A,e.OM,maxit=30,tol=1e-12,rtol=2e-12,atol=2e-14);attempt.update(converged=bool(so['converged']),residual=float(so['res']))
    if so['converged'] and not any(om.same_state(so['z0'],z)[0] for _,z in candidates):candidates.append(('census_'+ic,so['z0']))
   notes['attempts'].append(attempt)
 for source,z in candidates:
  duplicate=c.duplicate_seed(s,z,A,d['branches'])
  if duplicate['same_orbit']:notes['roots'].append({'source':source,'outcome':'duplicate_of_existing_trace',**duplicate});continue
  labels=[]
  for direction,target in [(+1,max(e.GRID)),(-1,.08)]:
   label=(f'endpoint{j}_' if j==50 else f'gap{j}_')+source+('_up' if direction>0 else '_down');branch=c.trace(unit,s,Q,label,z,A,direction,target,existing_branches=d['branches']);d['branches'].append(branch);labels.append(label)
   if branch.get('termination')=='returned_to_seed_orbit':break
  notes['roots'].append({'source':source,'outcome':'traced','traces':labels})
 notes['outcome']='processed' if candidates else 'no_corrected_endpoint_seed';store();return {'unit':unit,'j':j,'branches':len(d['branches']),'endpoint_seed_outcome':notes['outcome']}

if __name__=='__main__':
 import study_lock
 _writer_lock=study_lock.acquire()
 addendum={'time':time.strftime('%Y-%m-%d %H:%M:%S'),'reason':'Some main traces return toward the lower bound without covering the upper forcing endpoint. The observed endpoint is P3; it is not a P1 orbit.','j':50,'A':e.GRID[50],'reference_rule':'Construct a P1 shooting guess by averaging the P3 states at the same forcing phase. Try that average, then each cycle state in order. Only a converged k=1 shooting solution is accepted as the reference endpoint root.','rule':'Project the corrected full-model P1 root; on failure try own up/down P1 census states. Deduplicate against all nearby monotone passes. Trace unresolved roots in both directions; retain failures and numerical returns. Endpoint traces may stop after tight orbit association to an existing sampled segment: relative distance <1e-7, max scaled-component distance <1e-6, interpolation correction below .02 of its chord. Such numerical joins do not establish complete global branch connectivity.','unchanged':'Bases, dimensions, primary census, continuation step/tolerance settings, and score thresholds.'}
 p=e.RUN/'endpoint_seed_addendum.json'
 if not p.exists():p.write_text(json.dumps(addendum,indent=2));(e.RUN/'endpoint_seed_addendum.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'\n')
 reference=prepare_reference()
 import sys
 if '--reference-only' in sys.argv:raise SystemExit(0 if reference['converged'] else 1)
 results=[];failed=[]
 with ProcessPoolExecutor(max_workers=3,initializer=priority) as pool:
  futures={pool.submit(extend,u):u for u in e.PLAN['units']}
  for f in as_completed(futures):
   try:r=f.result();results.append(r);e.log({'event':'ENDPOINT_SEED_DONE',**r})
   except Exception as ex:failed.append({'unit':futures[f],'error':repr(ex)});e.log({'event':'ENDPOINT_SEED_FAILED','unit':futures[f],'error':repr(ex)})
   c.jsonwrite(e.RUN/'endpoint_seed_status.json',{'done':results,'failed':failed})
 if failed:raise RuntimeError(failed)
