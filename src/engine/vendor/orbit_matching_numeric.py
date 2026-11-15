"""Fixed-amplitude shooting comparison on every nearby monotone continuation pass."""
import numpy as np

def same_state(a,b):
 rel=float(np.linalg.norm(a-b)/max(1.,np.linalg.norm(b)));component=float(np.max(abs(a-b)/(1+abs(b))))
 return rel<1e-7 and component<1e-6,rel,component

def duplicate_all_passes(gc,s,seed,A,Om,branches):
 attempts=[]
 for bi,b in enumerate(branches):
  if 'A' not in b or len(b['A'])<2:continue
  p=np.log(b['A']);sign=np.sign(np.diff(p));cuts=[0]+(np.where(sign[1:]!=sign[:-1])[0]+1).tolist()+[len(p)-1];indices=set()
  for left,right in zip(cuts[:-1],cuts[1:]):
   j=left+int(np.argmin(abs(p[left:right+1]-np.log(A))))
   if abs(p[j]-np.log(A))<=.03:indices.add(j)
  for j in sorted(indices,key=lambda j:abs(p[j]-np.log(A))):
   sh=gc.shoot(s,b['z0'][j],A,Om,maxit=30,tol=1e-12,rtol=2e-12,atol=2e-14);row={'branch':bi,'point':j,'A_near':float(b['A'][j]),'converged':bool(sh['converged']),'residual':float(sh['res'])}
   if sh['converged']:
    same,rel,component=same_state(sh['z0'],seed);row.update(relative_distance=rel,scaled_component_distance=component)
    if same:return {'same_orbit':True,'matching':row,'attempts':attempts+[row]}
   attempts.append(row)
 return {'same_orbit':False,'attempts':attempts,'interpretation':'No duplicate resolved by these shooting guesses; not proof of a disconnected branch'}

def join_sampled_segment(gc,s,z,A,Om,branches):
 """Require a corrected orbit match inside an already sampled parameter bracket."""
 seed=None;weight=1+abs(z);p=np.log(A)
 for bi,b in enumerate(branches):
  if 'p' not in b:continue
  for i in np.where((b['p'][:-1]-p)*(b['p'][1:]-p)<=0)[0]:
   dp=b['p'][i+1]-b['p'][i]
   if dp==0:continue
   w=float((p-b['p'][i])/dp);guess=b['z0'][i]+w*(b['z0'][i+1]-b['z0'][i])
   if max(abs(guess-z)/weight)>.05:continue
   if seed is None:
    fixed=gc.shoot(s,z,A,Om,maxit=30,tol=1e-12,rtol=2e-12,atol=2e-14)
    if not fixed['converged']:return None
    seed=fixed['z0']
   sh=gc.shoot(s,guess,A,Om,maxit=30,tol=1e-12,rtol=2e-12,atol=2e-14)
   if not sh['converged']:continue
   same,rel,component=same_state(sh['z0'],seed);chord=np.linalg.norm((b['z0'][i+1]-b['z0'][i])/weight);correction=float(np.linalg.norm((sh['z0']-guess)/weight)/max(chord,1e-300))
   if same and correction<.02:return {'branch':bi,'point_bracket':int(i),'A':float(A),'relative_state_distance':rel,'scaled_component_distance':component,'correction_over_chord':correction,'matched_shooting_residual':float(sh['res']),'new_shooting_residual':float(fixed['res']),'interpretation':'Numerical orbit association on an existing sampled segment; not a proof of global branch connectivity'}
 return None
