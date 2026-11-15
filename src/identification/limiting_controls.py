import os
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
"""Linear limiting control: on a linear six-mode free decay the union of the three per-resonance spans must equal the
first three linear modes (LinearProjectorError). Synthetic record, no stored inputs. Writes OUTPUT_ROOT/exploration/limiting_controls.json."""
import sys,json,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));import paths as PT;sys.path.insert(0,str(Path(__file__).resolve().parent))
from stable_union import stable_union
import sm_basis as sm;PT.import_ncvd()
w=np.array([1.,1.5,2.3,3.2,4.1,5.7]);c=.05;t=np.linspace(0,30,5001);wd=np.sqrt(w*w-c*c/4);en=np.exp(-c*t[:,None]/2);q=en*np.sin(t[:,None]*wd);v=en*(wd*np.cos(t[:,None]*wd)-c/2*np.sin(t[:,None]*wd));acc=-q*w*w-c*v
r=sm.identify(q,v,acc,np.eye(6),[0,1,2],n_windows=10);blocks=[];ranks=[]
for m in range(3):
 U,sv,k=sm.robustness_svd(r['masters'][m]['S3']);ranks.append(k);blocks.append(U[:,:k])
Q,d=stable_union(blocks);E=np.eye(6)[:,:3];out={'linear_control':{'per_resonance_ranks':ranks,'union_rank':d['rank'],'projector_error':float(np.linalg.norm(Q@Q.T-E@E.T,2))},'cubic_limit_static_modal_derivative':'zero exactly because dKt/dq_j = 6*k3*x29*phi_j(29)*e29*e29^T at x29=0'}
assert ranks==[1,1,1] and d['rank']==3 and out['linear_control']['projector_error']<1e-10
json.dump(out,open(PT.out('exploration')/'limiting_controls.json','w'),indent=2);print(out)
