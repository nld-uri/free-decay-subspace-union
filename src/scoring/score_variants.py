"""Rest-only scoring of the second-release variant bases against same-P comparators (score_ladder rules)."""
import sys, json, pickle, numpy as np
from pathlib import Path
import sys as _sys; _sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths as PT
H=PT.DATA; OUT=PT.out(); _sys.path.insert(0,str(Path(__file__).resolve().parent)); import score_ladder as SL
def load(unit,d): return {j:pickle.load(open(H/d/unit/f'rest_{j:02d}.pkl','rb'))['record'] for j in range(51)}
groups={'12 windows (P=10)':('U10w12','variant_rest',[('MT10','ladder_rest'),('MD10','ladder_rest'),('POD10','ladder_rest')]),
        'accepted 16 windows (P=12)':('U12a','ladder_rest',[('MT12','ladder_rest'),('MD12','ladder_rest'),('POD12','ladder_rest')]),
        'new release s=0.0316 (P=11)':('U11rel','variant_rest',[('MT11','ladder_rest'),('MD11','ladder_rest'),('POD11','ladder_rest')]),
        '24 windows (P=14)':('U14w24','variant_rest',[('MT14','variant_rest'),('MD14','variant_rest'),('POD14','variant_rest')])}
out={}
for g,(u,d,rivals) in groups.items():
    a=SL.score(load(u,d)); row={'union':u,'tau':a['tau'],'tau_A50':a['tau_A50'],'aperA50':a['aper_where_full_P']}
    for r,dr in rivals:
        b=SL.score(load(r,dr)); R,n=SL.R(a,b); row[r]=dict(tau=b['tau'],dtau=a['tau']-b['tau'],R=R,Nc=n,aperA50=b['aper_where_full_P'])
    out[g]=row; print(g, json.dumps({k:(round(v,3) if isinstance(v,float) else v) for k,v in row.items() if not isinstance(v,dict)}), {r:(round(v['tau'],3),round(v['dtau'],3),round(v['R'],2) if v['R'] else None) for r,v in row.items() if isinstance(v,dict)})
json.dump(out,open(OUT/'variant_scores.json','w'),indent=1,default=float)
