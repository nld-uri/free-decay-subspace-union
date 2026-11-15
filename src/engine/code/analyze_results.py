"""Read-only aggregation; refuses final scoring with an incomplete census."""
import engine as e
import analysis_numeric as an,score_numeric as sc
import continuation as c
import numpy as np,pickle,json,csv,collections,sys
from extend_gap_seeds import intervals

def census(unit):
 paths=sorted((e.RUN/'results/census'/unit).glob('*.pkl'))
 records=[pickle.load(open(p,'rb'))['record'] for p in paths]
 keys={(x['j'],x['ic']) for x in records};expected={(j,ic) for j in range(51) for ic in e.PLAN['initial_conditions']}
 assert keys==expected and len(records)==255,f'{unit}: incomplete census ({len(records)}/255)'
 return {'records':records,'spec':{'grid':e.GRID}}

def reference(cen,branches):
 by=an.records_by_point(cen);_,scale=an.census_table(cen)
 return {'cen':cen,'groups':{j:an.cluster_point(rs,scale) for j,rs in by.items()},'x_ref':np.zeros(40),'branches':branches,'scale':scale}

def branchlist(unit):
 d=pickle.load(open(e.RUN/'results/continuation'/unit/'continuation.pkl','rb'))
 return [(b.get('start',{}).get('which',str(j)),b) for j,b in enumerate(d['branches']) if 'A' in b]

def refined_branchlist(unit):
 rows=pickle.load(open(e.RUN/'results/event_audit'/unit/'audit.pkl','rb'));raw=pickle.load(open(e.RUN/'results/continuation'/unit/'continuation.pkl','rb'))['branches'];out=[]
 for row in rows:
  if row['status']=='audited':br=row['traces'][-1]
  else:
   source=raw[row['branch']];i=row['i'];br={k:source[k][i:i+2] for k in ['p','A','Om','z0','mult','stable','tangent_p','amp','nit']};br['events']=e.gc.detect_events(br['p'],br['mult'],br['tangent_p'],br['A'],br['Om'],br['amp'])
  out.append((f"branch{row['branch']}_bracket{row['i']}",br))
 return out

def score(cen,ref,branches,lo,hi):
 red={(r['j'],r['ic']):r for r in cen['records']};rows=[];full,_=e.model('FULL')
 for rf in ref['cen']['records']:
  rr=red[(rf['j'],rf['ic'])];s,why=sc.record_score('S5',ref,rf,rr);err=None
  if s==1. and sc.cls(rf)==('P',1):err=sc.pointwise_error(rf,rr,full)
  rows.append({'j':rf['j'],'ic':rf['ic'],'A':rf['A'],'full':rf['type'],'red':rr['type'],'score':s,'why':why,'err':err})
 scored=[r['score'] for r in rows if r['score'] is not None];pw={(r['j'],r['ic']):r['err'] for r in rows if r['err'] is not None}
 fe=sc.events_of(ref['branches'],lo,hi,'A');re=sc.events_of(branches,lo,hi,'A');matches,unmatched=sc.match_events(fe,re,'A',False)
 return {'tau':float(np.mean(scored)),'n_scored':len(scored),'n_excluded':len(rows)-len(scored),'n_full_matches':sum(x==1 for x in scored),'n_half_matches':sum(x==.5 for x in scored),'n_mismatches':sum(x==0 for x in scored),'pointwise':pw,'pointwise_median':float(np.median(list(pw.values()))) if pw else None,'n_pointwise':len(pw),'rows':rows,'event_range':[float(lo),float(hi)],'events':matches,'n_events_full':len(fe),'n_events_matched':sum(v['p_red'] is not None for v in matches),'n_unmatched':len(unmatched),'unmatched_events':unmatched}

def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,np.generic):return x.item()
 return x

def main():
 cens={u:census(u) for u in e.PLAN['units']};branches={u:branchlist(u) for u in e.PLAN['units']}
 old=pickle.load(open(e.FREEDECAY/'census_scored_amp.pkl','rb'));oldb=pickle.load(open(e.FREEDECAY/'cont_scored_amp.pkl','rb'))
 refined={u:refined_branchlist(u) for u in e.PLAN['units']}
 refs={'fresh':reference(cens['FULL'],branches['FULL']),'frozen':reference(old,[('legacy_main',oldb)]),'fresh_refined':reference(cens['FULL'],refined['FULL'])};scores={};comparisons={}
 for name,ref in refs.items():
  lo,hi=min(e.GRID),max(e.GRID)
  if name=='frozen':hi=min(hi,max(oldb['A']))
  eventbranches=refined if name=='fresh_refined' else branches
  scores[name]={u:score(cens[u],ref,eventbranches[u],lo,hi) for u in e.PLAN['units'] if u!='FULL'}
  comparisons[name]={cleanunit:{other:sc.verdict(scores[name][cleanunit],scores[name][other]) for other in [f'MT{p}',f'MD{p}',f'POD{p}']} for p in [11,15] for cleanunit in [f'CLEAN{p}']}
  # Common main-branch range. Seed branches remain supplementary evidence.
  mains={u:next(b for tag,b in bs if tag=='main') for u,bs in branches.items()}
  commonhi=min(hi,min(float(max(b['A'])) for b in mains.values()));commonlo=max(lo,max(float(min(b['A'])) for b in mains.values()))
  scores[name+'_common_main_range']={u:score(cens[u],ref,eventbranches[u],commonlo,commonhi) for u in scores[name]}
 drift=[];oldby={(r['j'],r['ic']):r for r in old['records']}
 for r in cens['FULL']['records']:
  o=oldby[(r['j'],r['ic'])]
  if sc.cls(o)!=sc.cls(r):drift.append({'j':r['j'],'ic':r['ic'],'A':r['A'],'old':o['type'],'fresh':r['type']})
 coverage={u:[{'trace':tag,'points':len(b['A']),'min_A':float(min(b['A'])),'max_A':float(max(b['A'])),'last_A':float(b['A'][-1]),'termination':b.get('termination'),'numerical_return':b.get('numerical_return'),'numerical_join':b.get('numerical_join'),'events':b['events']} for tag,b in bs] for u,bs in branches.items()}
 seed_outcomes={}
 for u in e.PLAN['units']:
  data=pickle.load(open(e.RUN/'results/continuation'/u/'continuation.pkl','rb'));seed_outcomes[u]={'original_amplitudes':data['seed_notes'],'endpoint':data.get('endpoint_seed_notes'),'gap_seeds':data.get('gap_seed_notes',{}),'periodic_guess_recovery':data.get('periodic_guess_recovery',[])}
 coverage_ranges={u:dict(zip(['intervals','gaps'],intervals([b for tag,b in bs]))) for u,bs in branches.items()}
 summary={'complete_census_records':2295,'type_counts':{u:dict(collections.Counter(r['type'] for r in ce['records'])) for u,ce in cens.items()},'fresh_full_class_changes_from_frozen':drift,'scores':scores,'comparisons':comparisons,'coverage':coverage,'seed_outcomes':seed_outcomes,'coverage_ranges':coverage_ranges}
 e.save(e.RUN/'results/analysis.pkl',summary);c.jsonwrite(e.RUN/'results/analysis.json',clean(summary))
 for name,units in scores.items():
  for unit,s in units.items():
   path=e.RUN/'results'/f'scores_{name}_{unit}.csv'
   with open(path,'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=s['rows'][0]);w.writeheader();w.writerows(s['rows'])
 print(json.dumps({'records':2295,'full_class_changes':len(drift),'comparisons':comparisons},indent=2))

if __name__=='__main__':main()
