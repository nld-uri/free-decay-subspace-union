"""Segmented pseudo-arclength continuation with block rescaling and physical tangent transfer.
The frozen census/classifier is unchanged. Continuation saves every segment and seed outcome.
"""
import engine as e
import numpy as np,time,json,pickle,os,hashlib
import orbit_matching_numeric as om
import loop_check_numeric as lc

def jsonwrite(path,d):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(d,indent=2,default=lambda x:float(x) if isinstance(x,np.floating) else str(x)));os.replace(tmp,path)

def logline(unit,text):
 with open(e.RUN/'logs'/f'continuation_{unit}.log','a') as f:f.write(time.strftime('%H:%M:%S ')+text+'\n')

def merge_segments(segments):
 keys=['p','A','Om','z0','mult','stable','tangent_p','amp','nit'];out={k:np.concatenate([b[k] if j==0 else b[k][1:] for j,b in enumerate(segments)],axis=0) for k in keys}
 out.update(pname='logA',k=1,events=e.gc.detect_events(out['p'],out['mult'],out['tangent_p'],out['A'],out['Om'],out['amp']),segment_count=len(segments));return out

def trace(unit,sysm,Q,label,z0,A0,direction,target,existing_branches=None):
 cfg=e.PLAN['continuation'];folder=e.RUN/'results/continuation'/unit/label;folder.mkdir(parents=True,exist_ok=True);segments=[];z=np.asarray(z0,float);A=float(A0);physical_tangent=None;n2=len(z);ds=cfg['ds'];status='running';goal=np.log(target);globalstart=time.time();loop_checker=None;closure=None;join=None
 for i in range(cfg['max_segments']):
  path=folder/f'segment_{i:03d}.pkl'
  if path.exists():b=pickle.load(open(path,'rb'))
  else:
   sx=max(1.,float(np.max(abs(z[:sysm.n]))));sv=max(e.OM,float(np.max(abs(z[sysm.n:]))));scale=np.r_[np.full(sysm.n,sx),np.full(sysm.n,sv)]
   initial=None if physical_tangent is None else np.r_[physical_tangent[:-1]/scale,physical_tangent[-1]]
   try:
    b=e.gc.continue_branch(sysm,z,A,e.OM,pname='logA',p_end=goal,k=1,ds=ds,ds_min=cfg['ds_min'],ds_max=cfg['ds_max'],dp_max=cfg['dp_max'],max_pts=cfg['points_per_segment'],tol=cfg['tol'],rtol=cfg['rtol'],atol=cfg['atol'],direction=direction,zscale=scale,initial_tangent=initial,wall=900,p_bounds=(np.log(.08)-.05,np.log(max(e.GRID))+.05),amp_fun=lambda y:float((Q@y[:sysm.n])[28]),log=lambda text:logline(unit,label+' '+text))
   except Exception as ex:
    status='solver_exception';jsonwrite(folder/'failure.json',{'error':repr(ex),'A':A,'unit':unit,'label':label});break
   b['start']={'which':label,'direction':direction,'A':A0,'Om':e.OM};b['protocol_hash']=(e.RUN/'protocol.sha256').read_text().strip();e.save(path,b)
  offset=sum(len(x['A'])-1 for x in segments);segments.append(b);z=b['z0'][-1];A=float(b['A'][-1]);t=b['tangent_scaled'];physical_tangent=np.r_[t[:-1]*b['zscale'],t[-1]];ds=min(cfg['ds_max'],max(cfg['ds'],b['ds_final']))
  if loop_checker is None and len(b['A'])>1:loop_checker=lc.LoopCheck(e.gc,sysm,Q,e.OM,b)
  closure=loop_checker.check(b,offset) if loop_checker is not None else None
  enough=(direction>0 and A>=target) or (direction<0 and A<=target)
  if existing_branches and not enough and not closure:join=om.join_sampled_segment(e.gc,sysm,z,A,e.OM,existing_branches)
  status='joined_existing_trace' if join else ('returned_to_seed_orbit' if closure else ('target_reached' if enough else 'running'))
  info={'unit':unit,'trace':label,'segments':len(segments),'points':sum(len(x['A'])-1 for x in segments)+1,'last_A':A,'max_A':max(float(max(x['A'])) for x in segments),'min_A':min(float(min(x['A'])) for x in segments),'status':status,'elapsed':time.time()-globalstart}
  jsonwrite(folder/'status.json',info);e.log({'event':'CONTINUATION',**info})
  if enough or closure or join:break
  if len(b['A'])<cfg['points_per_segment']:
   if len(b['A'])>1 and b.get('wall',0)>=900:
    logline(unit,label+' resuming saved segment after wall-time checkpoint')
    continue
   status='stopped_before_target';break
 else:status='segment_limit'
 if segments:
  merged=merge_segments(segments)
  if closure:merged=lc.close_branch(merged,closure,e.gc)
  if join:merged['numerical_join']=join
  merged.update(start={'which':label,'direction':direction,'A':A0,'Om':e.OM},termination=status,numerical_addendum_hash=(e.RUN/'continuation_seed_addendum.sha256').read_text().strip());e.save(folder/'branch.pkl',merged);jsonwrite(folder/'status.json',{'unit':unit,'trace':label,'status':status,'points':len(merged['A']),'min_A':float(min(merged['A'])),'max_A':float(max(merged['A'])),'last_A':float(merged['A'][-1])});return merged
 return {'error':status,'events':[]}

def duplicate_seed(sysm,zseed,A,branches):
 return om.duplicate_all_passes(e.gc,sysm,zseed,A,e.OM,branches)

def unit_continuation(unit):
 sysm,Q=e.model(unit);folder=e.RUN/'results/continuation'/unit;folder.mkdir(parents=True,exist_ok=True);allbranches=[];notes=[]
 # Resume raw saved branches through trace(), never overwrite old segments.
 T=2*np.pi/e.OM;Y,info=e.gc.integrate(sysm,np.zeros(2*sysm.n),0,[600*T],.08,e.OM,rtol=1e-10,atol=1e-12)
 if info['status']!=0:raise RuntimeError('Initial low-amplitude settling failed')
 main=trace(unit,sysm,Q,'main',Y[-1],.08,+1,max(e.GRID));allbranches.append(main)
 full=pickle.load(open(e.FREEDECAY/'census_scored_amp.pkl','rb'));by={(r['j'],r['ic']):r for r in full['records']}
 for j in e.PLAN['continuation']['seed_grid_indices']:
  rf=by[(j,'rest')];A=float(rf['A']);guess=e.project(Q,rf['z_end']);sh=e.gc.shoot(sysm,guess,A,e.OM,maxit=25,rtol=1e-11,atol=1e-13);attempts=[{'source':'projected_FULL','converged':bool(sh['converged']),'residual':float(sh['res'])}];candidates=[]
  if sh['converged']:candidates.append(('projected_FULL',sh['z0']))
  else:
   for ic in ['up','down']:
    path=e.RUN/'results/census'/unit/f'{ic}_{j:02d}.pkl'
    if not path.exists():raise RuntimeError('Seed recovery requires completed up/down census histories at the fixed seed indices')
    rec=pickle.load(open(path,'rb'))['record'];attempt={'source':'census_'+ic,'type':rec['type']}
    if rec['type']=='P1':
     corrected=e.gc.shoot(sysm,rec['z_end_red'],A,e.OM,maxit=30,tol=1e-12,rtol=2e-12,atol=2e-14);attempt.update(converged=bool(corrected['converged']),residual=float(corrected['res']))
     if corrected['converged']:
      attempt['stable']=bool(max(abs(corrected['mult']))<1)
      if not any(om.same_state(corrected['z0'],z)[0] for _,z in candidates):candidates.append(('census_'+ic,corrected['z0']))
      else:attempt['duplicate_of_other_recovered_candidate']=True
    attempts.append(attempt)
  roots=[]
  for source,zseed in candidates:
   du=duplicate_seed(sysm,zseed,A,allbranches)
   if du['same_orbit']:roots.append({'source':source,'outcome':'duplicate_of_traced_orbit',**du});continue
   base=f'seed{j}' if source=='projected_FULL' else f'seed{j}_{source}'
   labels=[]
   for direction,target in [(+1,max(e.GRID)),(-1,.08)]:
    label=base+('_up' if direction>0 else '_down');allbranches.append(trace(unit,sysm,Q,label,zseed,A,direction,target));labels.append(label)
   roots.append({'source':source,'outcome':'new_seed_traced_both_directions','traces':labels})
  notes.append({'j':j,'A':A,'outcome':'seed_processed' if candidates else 'projected_seed_shooting_failed','attempts':attempts,'roots':roots})
 result={'unit':unit,'branches':allbranches,'seed_notes':notes,'protocol_hash':(e.RUN/'protocol.sha256').read_text().strip(),'numerical_addendum_hash':(e.RUN/'continuation_seed_addendum.sha256').read_text().strip()};e.save(folder/'continuation.pkl',result);jsonwrite(folder/'seed_notes.json',notes);return {'unit':unit,'branches':len(allbranches),'seed_notes':notes}
