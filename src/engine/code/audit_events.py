"""Post-run step-refinement audit. Candidate crossings do not establish bifurcation nondegeneracy."""
import engine as e
import continuation as c
import score_numeric as sc
import numpy as np,pickle,json
import crossing_audit_numeric as ca

def audit(unit):
 assert json.load(open(e.RUN/'adaptive_audit_validation.json'))['passed']
 s,Q=e.model(unit);data=pickle.load(open(e.RUN/'results/continuation'/unit/'continuation.pkl','rb'));folder=e.RUN/'results/event_audit'/unit;folder.mkdir(parents=True,exist_ok=True);rows=[]
 for bi,b in enumerate(data['branches']):
  if 'A' not in b:continue
  indices=sorted({v['i'] for v in b['events'] if v['kind'] in ['fold','PD','NS']})
  for i in indices:
   path=folder/f'branch{bi}_bracket{i}.pkl'
   if path.exists():rows.append(pickle.load(open(path,'rb')));continue
   z=b['z0'][i];scale=np.r_[np.full(s.n,max(1.,max(abs(z[:s.n])))),np.full(s.n,max(e.OM,max(abs(z[s.n:]))))]
   chord=np.r_[(b['z0'][i+1]-z)/scale,b['p'][i+1]-b['p'][i]];width=float(np.linalg.norm(chord));traces=[];row={'branch':bi,'i':i,'original_events':[v for v in b['events'] if v['i']==i],'arclength_width':width}
   try:
    obj=ca.LocalAudit(e.gc,s,Q,e.OM,b,i);coarse,fine,deep,checks,solves=obj.run();traces=[coarse,fine,deep]
    for subdiv,local in [(16,coarse),(32,fine)]:
     valid=sc.events_of([('local',local)],min(local['A'])-1e-10,max(local['A'])+1e-10,'A')
     row[f'events_{subdiv}']=valid;row[f'points_{subdiv}']=len(local['A'])
    row['crossing_checks']=checks;row['midpoint_solves']=solves;row['method']='Chord-normal adaptive bisection, depths 4/5; unresolved crossings refined to at most depth 12';row['max_periodic_residual']=max(p['residual'] for p in obj.points(obj.tree,12))
    direction_errors=[]
    for original in row['original_events']:
     same=[v for v in checks if v['kind']==original['kind'] and v['verified_direction']]
     if len(same)==1 and original.get('direction') and same[0]['verified_direction']!=original['direction']:
      direction_errors.append({'kind':original['kind'],'raw_A':original['A'],'refined_A':same[0]['A'],'raw_direction':original['direction'],'crossing_pair_direction':same[0]['verified_direction']})
    row['original_direction_disagreements']=direction_errors
    convergence=[]
    for event in row['events_32']:
     same=[a for a in row['events_16'] if a['kind']==event['kind']]
     near=min(same,key=lambda a:abs(np.log(a['A']/event['A']))) if same else None
     convergence.append({'kind':event['kind'],'A':event['A'],'change_logA':abs(float(np.log(near['A']/event['A']))) if near else None})
    row['refinement_comparison']=convergence;row['status']='audited';row['traces']=traces
   except Exception as ex:row['status']='audit_failed';row['error']=repr(ex)
   e.save(path,row);rows.append(row);e.log({'event':'EVENT_AUDIT','unit':unit,'branch':bi,'i':i,'status':row['status']})
 e.save(folder/'audit.pkl',rows);c.jsonwrite(folder/'summary.json',[{k:v for k,v in row.items() if k!='traces'} for row in rows]);return {'unit':unit,'brackets':len(rows),'failed':sum(r['status']!='audited' for r in rows)}

if __name__=='__main__':
 import sys
 import study_lock
 _writer_lock=study_lock.acquire()
 e.os.nice(10)
 from concurrent.futures import ProcessPoolExecutor,as_completed
 with ProcessPoolExecutor(max_workers=3) as pool:
  futures={pool.submit(audit,unit):unit for unit in (sys.argv[1:] or e.PLAN['units'])}
  for future in as_completed(futures):print(future.result(),flush=True)
