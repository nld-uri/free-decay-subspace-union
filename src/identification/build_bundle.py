"""Direct SVD of the stacked robustness bundle [S1 S3 S4 S5] (relative cutoff 1e-3) and matched P=8 comparators.
Reads only saved exploration results; writes candidates_bundle.npz next to this folder."""
import numpy as np, json, scipy.linalg as sl
from pathlib import Path
import sys as _sys; _sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths as PT
X=PT.EXPL; OUT=PT.out()
z=np.load(X/'identified_shapes.npz'); sh=z['shape']
D=json.load(open(X/'candidate_diagnostics.json'))['selections']
b=np.load(PT.STUDY/'bases.npz')
track={1:0,3:1,4:2,5:3}   # tracks stored in excited-first order
out={}; info={}
for arm,name in [('passed','U8_bundle'),('all','U9_bundle')]:
    blocks=[]
    for det in D[arm]['details']:
        M=np.array([sh[w][track[det['mode']],:] for w in det['windows']]).T; M/=np.linalg.norm(M,axis=0)
        s=np.linalg.svd(M,compute_uv=False); assert np.allclose(s/s[0],det['sv'][:len(s)],atol=1e-9)
        blocks.append(M)
    U,s,_=np.linalg.svd(np.hstack(blocks),full_matrices=False); s/=s[0]; r=int((s>1e-3).sum())
    assert name.startswith(f'U{r}'); out[name]=U[:,:r]
    info[name]={'arm':arm,'rank':r,'sv':s[:r+3].tolist(),'max_angle_to_CLEAN11_deg':float(np.degrees(sl.subspace_angles(U[:,:r],b['CLEAN11'])).max())}
for k in ['MT','MD','POD']: out[f'{k}8']=b[f'{k}11'][:,:8]
out['CLEAN11']=b['CLEAN11']
np.savez(OUT/'candidates_bundle.npz',**out); json.dump(info,open(OUT/'bundle_info.json','w'),indent=1)
print(json.dumps(info,indent=1))
