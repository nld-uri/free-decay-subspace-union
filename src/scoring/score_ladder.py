"""Rest-start scoring of the ladder with the protocol's own record_score / pointwise_error.
Reference = full five-history FULL census (groups, x_ref) of the revised study; only rest records are scored.
Stored census units are scored the same way (rest records only) for calibration."""
import sys, pickle, json, numpy as np
from pathlib import Path
import sys as _sys; _sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths as PT
H=PT.DATA; ST=PT.STUDY; OUT=PT.out()
sys.path.insert(0,str(PT.ENGINE_CODE)); import engine as E; import analyze_results as AR; import score_numeric as sc
full,_=E.model('FULL'); cen=AR.census('FULL'); ref=AR.reference(cen,[])
rest_full={r['j']:r for r in cen['records'] if r['ic']=='rest'}
def load(unit,stored):
    d=(PT.CENSUS/unit) if stored else (PT.LADDER_REST/unit)
    return {j:pickle.load(open(d/f'rest_{j:02d}.pkl','rb'))['record'] for j in range(51) if (d/f'rest_{j:02d}.pkl').exists()}
def score(recs):
    rows=[]
    for j,rf in rest_full.items():
        if j not in recs: continue
        rr=recs[j]; s,why=sc.record_score('S5',ref,rf,rr); e=sc.pointwise_error(rf,rr,full) if (s==1. and sc.cls(rf)==('P',1)) else None
        rows.append(dict(j=j,A=rf['A'],full=rf['type'],red=rr['type'],score=s,err=e))
    sc_=[r['score'] for r in rows if r['score'] is not None]
    hi=[r for r in rows if r['A']>=50 and r['score'] is not None]
    return dict(n=len(rows),n_scored=len(sc_),tau=float(np.mean(sc_)) if sc_ else None,
                tau_A50=float(np.mean([r['score'] for r in hi])) if hi else None,n_A50=len(hi),
                aper_where_full_P=sum(1 for r in rows if r['A']>=50 and r['full'].startswith('P') and r['red'] in ('CH','QP','UND')),
                err={r['j']:r['err'] for r in rows if r['err'] is not None},rows=rows)
def R(a,b):
    c=sorted(set(a['err'])&set(b['err']))
    return (float(np.median([a['err'][j] for j in c])/np.median([b['err'][j] for j in c])),len(c)) if len(c)>=5 else (None,len(c))
if __name__=='__main__':
    out={}
    ladder={9:'U9b',10:'U10a',11:'U11a',12:'U12a'}
    for P,u in ladder.items():
        for unit in [u,f'MT{P}',f'MD{P}',f'POD{P}']: out[unit]=score(load(unit,False))
    # Calibration rows for the earlier P = 11 / 15 census units; those records are not part of this
    # archive, so the rows are produced only when the unit folders are present under STUDY_ROOT.
    for unit in ['CLEAN11','CLEAN15','MT11','MD11','POD11','MT15','MD15','POD15']:
        if (PT.CENSUS/unit).is_dir(): out['stored_'+unit]=score(load(unit,True))
    print(f"{'unit':16s} {'n':>3s} {'tau':>6s} {'tauA50':>6s} {'aperWhereFullP(A>=50)':>8s} {'medErr':>8s} {'NP1':>4s}")
    for k,v in out.items():
        me=np.median(list(v['err'].values())) if v['err'] else np.nan
        print(f"{k:16s} {v['n']:3d} {v['tau'] if v['tau'] is not None else float('nan'):6.3f} {v['tau_A50'] if v['tau_A50'] is not None else float('nan'):6.3f} {v['aper_where_full_P']:8d} {me:8.4f} {len(v['err']):4d}")
    print('pairwise (union vs rival): dtau, R, Nc')
    pw={}
    for P,u in ladder.items():
        for k in ('MT','MD','POD'):
            a,b=out[u],out[f'{k}{P}']; r,n=R(a,b); pw[f'{u}/{k}{P}']=dict(dtau=a['tau']-b['tau'] if a['tau'] is not None and b['tau'] is not None else None,R=r,Nc=n)
            print(f"  {u}/{k}{P}: dtau {pw[f'{u}/{k}{P}']['dtau']}, R {r}, Nc {n}")
    json.dump({'scores':{k:{kk:vv for kk,vv in v.items() if kk!='err'} for k,v in out.items()},'pairwise':pw},open(OUT/'ladder_scores.json','w'),indent=1,default=float)
