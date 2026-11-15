"""Isolated numerical engine. All outputs stay under the study working tree RUN (STUDY_ROOT)."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:os.environ[k]='1'
import tempfile;os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ.setdefault('NUMBA_CACHE_DIR',os.path.join(tempfile.gettempdir(),'union_census_numba'))
from pathlib import Path
import sys,time,json,pickle,hashlib,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]));import paths as _paths
RUN=_paths.STUDY;sys.path.insert(0,str(_paths.ENGINE_VENDOR))  # RUN: study working tree (data), see src/paths.py
import gatecore as gc
import gatecore_sparse as _sparse_gc
# The full-chain variational equations contain exact zeros. The optional
# implementation skips those pairs in the same index order. Reduced models
# retain the original dense implementation. Validation is saved before use.
assert json.load(open(RUN/'sparse_kernel_validation.json'))['passed']
_dense_integrate=gc.integrate
def _selected_integrate(sysm,*args,**kwargs):
 return (_sparse_gc.integrate if sysm.n==40 else _dense_integrate)(sysm,*args,**kwargs)
gc.integrate=_selected_integrate
import transient_numeric as tn
PLAN=json.load(open(RUN/'protocol.json'));assert hashlib.sha256((RUN/'protocol.json').read_bytes()).hexdigest()==(RUN/'protocol.sha256').read_text().strip()
BASES=np.load(RUN/'bases.npz');OM=PLAN['Om'];GRID=PLAN['grid'];FREEDECAY=_paths.FREEDECAY

def save(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 with open(tmp,'wb') as f:pickle.dump(data,f,protocol=4)
 os.replace(tmp,path)

def model(unit):
 N=40;K=np.diag(np.full(N,2.0176))-np.diag(np.ones(N-1),1)-np.diag(np.ones(N-1),-1);w=np.sqrt(np.linalg.eigvalsh(K));al=.02*w[0]*w[2]/(w[0]+w[2]);be=.02/(w[0]+w[2]);C=al*np.eye(N)+be*K;g=np.eye(N)[:,28];b=np.eye(N)[:,20]
 full=gc.ForcedSystem(K,C,b,elements=[(g,.4,2),(g,1.,3)],name='S5_revised')
 if unit=='FULL':return full,np.eye(40)
 r=gc.galerkin_rom(full,BASES[unit]);return r,r.Phi

def project(Q,z):return np.r_[Q.T@z[:40],Q.T@z[40:]]
def lift(Q,z):
 z=np.atleast_2d(z);P=Q.shape[1];return np.hstack([z[:,:P]@Q.T,z[:,P:]@Q.T])

def initial(Q,kind,j):
 if kind in ['up','down','rest']:return np.zeros(2*Q.shape[1])
 rng=np.random.default_rng(100003*int(kind[4:])+j);sx,sv=PLAN['random_scales'];z=np.r_[sx*rng.standard_normal(40)/np.sqrt(40),sv*rng.standard_normal(40)/np.sqrt(40)];return project(Q,z)

def compact(raw,Q,kind,j):
 keep=['type','A','Om','n_set','n_samp','wall','period','mult_max','lyap','rho_peak','confirm']
 r={k:raw[k] for k in keep if k in raw};r.update(ic=kind,j=j)
 if 'section' in raw:
  S=lift(Q,raw['section']);r.update(strobe_x=S[:,28],strobe_v=S[:,68],strobe_last=S[-1],mismatch_min=float(np.min(raw['mismatch'])),strobe_states=S[-400:].astype(np.float32),strobe_states_red=raw['section'][-400:].astype(np.float32))
 if 'dense' in raw:
  D=lift(Q,raw['dense']);r.update(dense_x=D[:,28],dense_states=D.astype(np.float32),amp=float(np.max(np.linalg.norm(D[:,:40],axis=1))))
 if raw.get('z_end') is not None:r.update(z_end_red=raw['z_end'],z_end=lift(Q,raw['z_end'])[0])
 return r

def census_record(sysm,Q,kind,j,z0):
 kw={k:PLAN['census'][k] for k in ['n_set','n_samp','n_lyap','rtol','atol','mmax','per_tol','lam_chaos','lam_qp']};t=time.time()
 raw=gc.settle_and_classify(sysm,z0,GRID[j],OM,seed=j,n_dense=32,dense_per=8,**kw)
 if raw.get('type')=='DIV':raise RuntimeError('Numerical integration failed; physical divergence not assigned')
 carry=raw.get('z_end',z0).copy();r=compact(raw,Q,kind,j)
 if r['type'] in ['QP','CH','UND']:
  rr={'A':r['A'],'Om':OM,'z_end':r['z_end_red'],'strobe_states':r['strobe_states_red']};check=tn.check_record(sysm,rr,kw['n_lyap']);r['transient_check']=check
  if check.get('slow_transient'):r['type_orig']=r['type'];r['type']='P1'
 r['wall']=time.time()-t;return r,carry

def log(data):
 print(json.dumps(data,default=lambda x:float(x) if isinstance(x,np.floating) else str(x)),flush=True)

def census_task(task):
 unit,kind,indices=task;sysm,Q=model(unit);carry=None;summary=[]
 for j in indices:
  path=RUN/'results/census'/unit/f'{kind}_{j:02d}.pkl'
  if path.exists():
   d=pickle.load(open(path,'rb'));carry=d['carry'];summary.append(d['record']['type']);continue
  z0=carry if kind in ['up','down'] and carry is not None else initial(Q,kind,j)
  try:
   r,carry=census_record(sysm,Q,kind,j,z0);save(path,{'record':r,'carry':carry,'unit':unit,'protocol_hash':(RUN/'protocol.sha256').read_text().strip()});summary.append(r['type']);log({'event':'record','unit':unit,'ic':kind,'j':j,'A':GRID[j],'type':r['type'],'seconds':round(r['wall'],2)})
  except Exception as e:
   save(RUN/'results/failures'/f'{unit}_{kind}_{j:02d}.pkl',{'task':task,'j':j,'error':repr(e),'initial':z0});raise
 return {'unit':unit,'ic':kind,'n':len(indices),'types':summary}
