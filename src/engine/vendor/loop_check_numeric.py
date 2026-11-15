"""Numerical seed-orbit return check, not an invariant-set completeness proof."""
import numpy as np

class LoopCheck:
 def __init__(self,gc,s,Q,Om,first):
  self.gc,self.s,self.Q,self.Om=gc,s,Q,Om;self.A=float(first['A'][0]);self.p=np.log(self.A);self.z=first['z0'][0];self.root=None;self.scale=first['zscale'];self.tangent=np.r_[(first['z0'][1]-self.z)/self.scale,first['p'][1]-self.p] if len(first['A'])>1 else None

 def check(self,segment,offset):
  if self.tangent is None:return None
  p=segment['p'];Z=segment['z0']
  for i in range(1,len(p)):
   if offset+i<20 or (p[i-1]-self.p)*(p[i]-self.p)>0 or p[i]==p[i-1]:continue
   w=float((self.p-p[i-1])/(p[i]-p[i-1]));guess=Z[i-1]+w*(Z[i]-Z[i-1]);near=float(np.max(abs(guess-self.z)/(1+abs(self.z))))
   if near>.02:continue
   delta=np.r_[(Z[i]-Z[i-1])/self.scale,p[i]-p[i-1]];cos=float(delta@self.tangent/np.linalg.norm(delta)/np.linalg.norm(self.tangent))
   if cos<.98:continue
   if self.root is None:
    original=self.gc.shoot(self.s,self.z,self.A,self.Om,maxit=30,tol=1e-12,rtol=2e-12,atol=2e-14)
    if not original['converged']:continue
    self.root=original['z0']
   sh=self.gc.shoot(self.s,guess,self.A,self.Om,maxit=30,tol=1e-12,rtol=2e-12,atol=2e-14)
   if not sh['converged']:continue
   distance=float(np.max(abs(sh['z0']-self.root)/(1+abs(self.root))));correction=float(np.linalg.norm((sh['z0']-guess)/self.scale)/max(1e-300,np.linalg.norm(delta)))
   if distance<1e-7 and correction<.02:
    return {'global_right_index':offset+i,'A':self.A,'p':self.p,'scaled_component_distance':distance,'forward_tangent_cosine':cos,'correction_over_chord':correction,'shooting_residual':float(sh['res']),'z0':sh['z0'],'mult':sh['mult'],'stable':bool(max(abs(sh['mult']))<1),'tangent_p':float(self.tangent[-1]/np.linalg.norm(self.tangent)),'amp':float((self.Q@sh['z0'][:self.s.n])[28]),'nit':sh['it']}
  return None

def close_branch(branch,closure,gc):
 k=closure['global_right_index']
 for name in ['p','A','Om','z0','mult','stable','tangent_p','amp','nit']:
  value=branch['Om'][0] if name=='Om' else closure[name]
  branch[name]=np.concatenate([branch[name][:k],np.asarray([value])],axis=0)
 branch['events']=gc.detect_events(branch['p'],branch['mult'],branch['tangent_p'],branch['A'],branch['Om'],branch['amp']);branch['numerical_return']={k:v for k,v in closure.items() if k not in ['z0','mult']};return branch
