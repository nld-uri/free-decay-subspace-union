"""Adaptive chord-normal bisection of an already continued periodic-orbit bracket.
No change to primary integrations or the original event scorer.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

KINDS=('fold','PD','NS')

def crossing_check(br,ev):
 i=ev['i'];a=br['mult'][i];b=br['mult'][i+1];ii,jj=linear_sum_assignment(abs(a[:,None]-b));hits=[];directions=[]
 for j,k in zip(ii,jj):
  x,y=a[j],b[k];real=abs(x.imag)<1e-7*max(1.,abs(x)) and abs(y.imag)<1e-7*max(1.,abs(y))
  if ev['kind']=='PD':yes=real and (x.real+1)*(y.real+1)<0
  elif ev['kind']=='fold':yes=real and (x.real-1)*(y.real-1)<0
  else:yes=(not real) and abs(x.imag)>1e-7 and abs(y.imag)>1e-7 and (abs(x)-1)*(abs(y)-1)<0
  if yes:
   hits.append({'left_real':float(x.real),'left_imag':float(x.imag),'right_real':float(y.real),'right_imag':float(y.imag)})
   directions.append('loses' if abs(x)<1 and abs(y)>1 else 'gains')
 na=int(sum(abs(a)>1));nb=int(sum(abs(b)>1))
 status='unit_crossing_bracketed' if hits else ('multiplier_rearrangement_without_resolved_unit_crossing' if na==nb and ev['kind']!='fold' else 'unresolved')
 verified_direction=directions[0] if len(set(directions))==1 else ('mixed' if directions else None)
 return {'kind':ev['kind'],'A':ev['A'],'i':i,'status':status,'unstable_count_left':na,'unstable_count_right':nb,'matched_crossing_pairs':hits,'verified_direction':verified_direction,'legacy_direction':ev.get('direction'),'legacy_direction_disagrees':bool(verified_direction and ev.get('direction') and verified_direction!=ev['direction'])}

class LocalAudit:
 def __init__(self,gc,s,Q,Om,branch,i):
  self.gc,self.s,self.Q,self.Om=gc,s,Q,Om;self.n=s.n
  z=branch['z0'][i];self.scale=np.r_[np.full(self.n,max(1.,max(abs(z[:self.n])))),np.full(self.n,max(Om,max(abs(z[self.n:]))))]
  ul=np.r_[branch['z0'][i]/self.scale,branch['p'][i]];ur=np.r_[branch['z0'][i+1]/self.scale,branch['p'][i+1]];self.orientation=(ur-ul)/np.linalg.norm(ur-ul)
  self.left=self.point(ul,0);self.right=self.point(ur,0);self.tree={'l':self.left,'r':self.right,'depth':0};self.solves=0

 def evaluate(self,u):
  z=u[:-1]*self.scale;p=float(u[-1]);A=float(np.exp(p))
  if not np.isfinite(A) or A<=0 or A>1e5:raise RuntimeError('Local audit left parameter trust region')
  y,M,info=self.gc.flow_map(self.s,z,A,self.Om,tangent=True,rtol=2e-12,atol=2e-14)
  if info['status']!=0:raise RuntimeError('Local variational integration failed')
  R=y-z;dp=1e-6*max(1.,abs(p));yp,_,ip=self.gc.flow_map(self.s,z,float(np.exp(p+dp)),self.Om,rtol=2e-12,atol=2e-14);ym,_,im=self.gc.flow_map(self.s,z,float(np.exp(p-dp)),self.Om,rtol=2e-12,atol=2e-14)
  if ip['status'] or im['status']:raise RuntimeError('Local parameter derivative failed')
  J=np.column_stack(((M-np.eye(2*self.n))*self.scale[None,:],(yp-ym)/(2*dp)))
  return R,J,M

 def point(self,u,it,evaluated=None):
  R,J,M=self.evaluate(u) if evaluated is None else evaluated;_,_,Vt=np.linalg.svd(J);t=Vt[-1]
  if t@self.orientation<0:t=-t
  return {'u':u.copy(),'p':float(u[-1]),'A':float(np.exp(u[-1])),'z0':u[:-1]*self.scale,'mult':np.linalg.eigvals(M),'tangent_p':float(t[-1]),'amp':float((self.Q@(u[:self.n]*self.scale[:self.n]))[28]),'nit':it,'residual':float(np.linalg.norm(R)/max(1.,np.linalg.norm(u[:-1]*self.scale)))}

 def midpoint(self,l,r):
  mid=(l['u']+r['u'])/2;chord=r['u']-l['u'];width=float(np.linalg.norm(chord));normal=chord/width;u=mid.copy()
  for it in range(14):
   R,J,M=self.evaluate(u);F=np.r_[R,normal@(u-mid)]
   if np.linalg.norm(R)/max(1.,np.linalg.norm(u[:-1]*self.scale))<1e-10 and abs(F[-1])<1e-11:
    if np.linalg.norm(u-mid)>.5*width:raise RuntimeError('Local midpoint changed branch')
    self.solves+=1;return self.point(u,it,(R,J,M))
   du=np.linalg.solve(np.vstack([J,normal]),-F);length=float(np.linalg.norm(du));u+=du*min(1.,.25*width/max(length,1e-300))
   if np.linalg.norm(u-mid)>width:raise RuntimeError('Local midpoint escaped trust region')
  raise RuntimeError('Local midpoint correction failed')

 def trace(self,points):
  out={k:np.array([p[k] for p in points]) for k in ['p','A','z0','mult','tangent_p','amp','nit']};out['Om']=np.full(len(points),self.Om);out['stable']=np.max(abs(out['mult']),axis=1)<1;out['events']=[x for x in self.gc.detect_events(out['p'],out['mult'],out['tangent_p'],out['A'],out['Om'],out['amp']) if x['kind'] in KINDS];return out

 def events(self,l,r):return self.trace([l,r])['events']

 def refine(self,node,target,unresolved_only=False):
  depth=node['depth'];ev=self.events(node['l'],node['r'])
  if depth>=target or (depth>=2 and not ev):return
  if unresolved_only:
   br=self.trace([node['l'],node['r']]);checks=[crossing_check(br,v) for v in br['events']]
   if depth>=5 and not any(x['status']=='unresolved' for x in checks):return
  if 'mid' not in node:
   m=self.midpoint(node['l'],node['r']);node['mid']=m;node['left']={'l':node['l'],'r':m,'depth':depth+1};node['right']={'l':m,'r':node['r'],'depth':depth+1}
  self.refine(node['left'],target,unresolved_only);self.refine(node['right'],target,unresolved_only)

 def points(self,node,depth):
  if node['depth']>=depth or 'mid' not in node:return [node['l'],node['r']]
  return self.points(node['left'],depth)[:-1]+self.points(node['right'],depth)

 def run(self):
  self.refine(self.tree,4);coarse=self.trace(self.points(self.tree,4));self.refine(self.tree,5);fine=self.trace(self.points(self.tree,5));self.refine(self.tree,12,True);deep=self.trace(self.points(self.tree,12));checks=[crossing_check(deep,v) for v in deep['events']]
  return coarse,fine,deep,checks,self.solves
