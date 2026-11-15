"""Rest-start records for the ladder through the frozen census engine (read-only import of
src/engine/code/engine.py). Writes OUTPUT_ROOT/variant_rest/<unit>/rest_jj.pkl."""
import sys, os, pickle, time, json, argparse, numpy as np
from pathlib import Path
import sys as _sys; _sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths as PT
H=PT.DATA; ST=PT.STUDY
sys.path.insert(0,str(PT.ENGINE_CODE)); import engine as E; gc=E.gc
L=np.load(H/'variant_bases.npz'); OUT=PT.out('variant_rest')
_full=[None]
def task(t):
    unit,j=t; path=OUT/unit/f'rest_{j:02d}.pkl'
    if path.exists(): return unit,j,pickle.load(open(path,'rb'))['record']['type'],0.0
    gc.wait_for_load(12.0)
    if _full[0] is None: _full[0]=E.model('FULL')[0]
    rom=gc.galerkin_rom(_full[0],L[unit]); Q=rom.Phi
    r,carry=E.census_record(rom,Q,'rest',j,np.zeros(2*Q.shape[1]))
    E.save(path,{'record':r,'carry':carry,'unit':unit,'protocol_hash':(ST/'protocol.sha256').read_text().strip()})
    print(json.dumps({'unit':unit,'j':j,'A':E.GRID[j],'type':r['type'],'s':round(r['wall'],1)}),flush=True); return unit,j,r['type'],r['wall']
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--units',nargs='+',default=None); p.add_argument('--j',nargs='+',type=int,default=None); p.add_argument('--workers',type=int,default=3); a=p.parse_args()
    units=a.units or list(L.files); js=a.j if a.j is not None else list(range(len(E.GRID)))
    tasks=[(u,j) for j in sorted(js,reverse=True) for u in units]
    if a.workers==1: res=[task(t) for t in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=a.workers) as ex: res=list(ex.map(task,tasks,chunksize=1))
    print('done',len(res))
