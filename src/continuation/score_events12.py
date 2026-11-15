"""Event and coverage scoring for the P = 12 units with the study's own analyze_results functions
(raw and refined FULL references; full range and common main-trace range over FULL + the four units)."""
import sys, os, json, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths as PT
sys.path.insert(0, str(PT.ENGINE_CODE))
import engine as e, analyze_results as AR, score_numeric as sc
from extend_gap_seeds import intervals
U=sys.argv[1:] or ['U12a','MT12','MD12','POD12']; ALL=['FULL']+U
cens={u:AR.census(u) for u in ALL}; br={u:AR.branchlist(u) for u in ALL}; rb={u:AR.refined_branchlist(u) for u in ALL}
refs={'raw':AR.reference(cens['FULL'],br['FULL']),'refined':AR.reference(cens['FULL'],rb['FULL'])}
lo,hi=min(e.GRID),max(e.GRID)
mains={u:next(b for t,b in br[u] if t=='main') for u in ALL}
chi=min(hi,min(float(max(b['A'])) for b in mains.values())); clo=max(lo,max(float(min(b['A'])) for b in mains.values()))
out={'common_main_range':[clo,chi],'units':{}}
for u in U:
    row={}
    for name,ref in refs.items():
        evb=rb if name=='refined' else br
        for rng,(a,b) in {'full':(lo,hi),'common':(clo,chi)}.items():
            s=AR.score(cens[u],ref,evb[u],a,b)
            row[f'{name}_{rng}']=dict(tau=s['tau'],n_events_full=s['n_events_full'],matched=s['n_events_matched'],unmatched=s['n_unmatched'])
    cov,gaps=intervals([b for t,b in br[u]]); row['coverage']=cov; row['gaps']=gaps
    aud=pickle.load(open(e.RUN/'results/event_audit'/u/'audit.pkl','rb'))
    row['audit']=dict(brackets=len(aud),failed=sum(r['status']!='audited' for r in aud))
    d=pickle.load(open(e.RUN/'results/continuation'/u/'continuation.pkl','rb'))
    row['traces']=[(t,round(float(min(b['A'])),3),round(float(max(b['A'])),1),b.get('termination')) for t,b in br[u]]
    out['units'][u]=row
    print(u, {k:(v['matched'],v['n_events_full'],v['unmatched']) for k,v in row.items() if isinstance(v,dict) and 'matched' in v}, 'tau',round(row['raw_full']['tau'],4),'gaps',gaps,'audit',row['audit'])
print('common main range',out['common_main_range'])
json.dump(out,open(PT.out()/('events12_scores.json' if len(U)==4 else 'events12_scores_partial.json'),'w'),indent=1,default=float)
