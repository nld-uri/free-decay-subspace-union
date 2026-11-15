"""Five-history scoring of the P = 12 census with the study's own rules (record_score, pointwise_error,
band_tau, common-record ratio bands). Stored P = 11 / 15 units scored identically for reference."""
import sys, pickle, json, numpy as np
from pathlib import Path
import sys as _sys; _sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths as PT
H=PT.DATA; ST=PT.STUDY; OUT=PT.out()
sys.path.insert(0,str(PT.ENGINE_CODE)); import engine as E; import analyze_results as AR; import score_numeric as sc
full,_=E.model('FULL'); cenF=AR.census('FULL'); ref=AR.reference(cenF,[])
def load(unit,d):
    recs=[pickle.load(open(p,'rb'))['record'] for p in sorted(Path(d).glob('*.pkl'))]
    assert len(recs)==255,(unit,len(recs)); return {(r['j'],r['ic']):r for r in recs}
def score(red):
    rows=[]
    for rf in cenF['records']:
        rr=red[(rf['j'],rf['ic'])]; s,why=sc.record_score('S5',ref,rf,rr)
        e=sc.pointwise_error(rf,rr,full) if (s==1. and sc.cls(rf)==('P',1)) else None
        rows.append(dict(j=rf['j'],ic=rf['ic'],A=rf['A'],full=rf['type'],red=rr['type'],score=s,err=e))
    S=[r['score'] for r in rows if r['score'] is not None]; hi=[r for r in rows if r['A']>=50 and r['score'] is not None]
    return dict(tau=float(np.mean(S)),n=len(S),full_matches=sum(x==1 for x in S),half=sum(x==.5 for x in S),
        tau_A50=float(np.mean([r['score'] for r in hi])),n_A50=len(hi),
        aper_where_full_P_A50=sum(1 for r in rows if r['A']>=50 and r['full'].startswith('P') and r['red'] in ('CH','QP','UND')),
        err={f"{r['j']}_{r['ic']}":r['err'] for r in rows if r['err'] is not None},rows=rows)
def band_R(R):
    return 'WIN' if R<=.5 else 'LOSS' if R>=2 else 'TIE' if .8<=R<=1.25 else 'marginal'
if __name__=='__main__':
    out={u:score(load(u,PT.CENSUS/u)) for u in ['U12a','MT12','MD12','POD12']}
    # Reference rows for the earlier P = 11 / 15 units (not archived here): scored only if present.
    for u in ['CLEAN11','MD11','CLEAN15','MD15']:
        if (PT.CENSUS/u).is_dir(): out['stored_'+u]=score(load(u,PT.CENSUS/u))
    print(f"{'unit':15s} {'tau':>6s} {'full/half':>9s} {'tauA50':>6s} {'aperA50':>7s} {'medErr':>7s} {'NP1':>4s}")
    for k,v in out.items(): print(f"{k:15s} {v['tau']:6.4f} {v['full_matches']:4d}/{v['half']:<4d} {v['tau_A50']:6.3f} {v['aper_where_full_P_A50']:7d} {np.median(list(v['err'].values())):7.4f} {len(v['err']):4d}")
    pw={}
    for k in ['MT12','MD12','POD12']:
        a,b=out['U12a'],out[k]; c=sorted(set(a['err'])&set(b['err'])); R=float(np.median([a['err'][x] for x in c])/np.median([b['err'][x] for x in c]))
        pw[k]=dict(dtau=a['tau']-b['tau'],tau_band=sc.band_tau(a['tau'],b['tau']),R=R,R_band=band_R(R),Nc=len(c)); print('U12a vs',k,pw[k])
    json.dump({'scores':{k:{kk:vv for kk,vv in v.items()} for k,v in out.items()},'pairwise':pw},open(OUT/'census12_scores.json','w'),default=float)
