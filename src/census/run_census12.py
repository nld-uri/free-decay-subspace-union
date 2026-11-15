"""Five-history census for U12a/MT12/MD12/POD12 via the frozen engine (read-only import).
Writes OUTPUT_ROOT/study/results/census/<unit>/<ic>_jj.pkl in the study's record format. Histories as in launch_census.py."""
import sys, os, pickle, json, shutil, numpy as np
from pathlib import Path
import sys as _sys; _sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import paths as PT
H=PT.DATA; ST=PT.STUDY
sys.path.insert(0,str(PT.ENGINE_CODE)); import engine as E; gc=E.gc
L=np.load(H/'ladder_bases.npz'); OUT=PT.out('study','results','census'); UNITS=['U12a','MT12','MD12','POD12']; n=len(E.GRID)
def chain(task):
    unit,ic,js=task; full=E.model('FULL')[0]; rom=gc.galerkin_rom(full,L[unit]); Q=rom.Phi; carry=None
    for j in js:
        path=OUT/unit/f'{ic}_{j:02d}.pkl'
        if path.exists(): carry=pickle.load(open(path,'rb'))['carry']; continue
        gc.wait_for_load(12.0)
        z0=carry if ic in ('up','down') and carry is not None else E.initial(Q,ic,j)
        r,carry=E.census_record(rom,Q,ic,j,z0)
        E.save(path,{'record':r,'carry':carry,'unit':unit,'protocol_hash':(ST/'protocol.sha256').read_text().strip()})
        print(json.dumps({'unit':unit,'ic':ic,'j':j,'type':r['type'],'s':round(r['wall'],1)}),flush=True)
    return unit,ic,len(js)
if __name__=='__main__':
    for u in UNITS:
        (OUT/u).mkdir(parents=True,exist_ok=True)
        for j in range(n):
            src=PT.LADDER_REST/u/f'rest_{j:02d}.pkl'; dst=OUT/u/f'rest_{j:02d}.pkl'
            if not dst.exists(): shutil.copy2(src,dst)
    jobs=[]
    for u in UNITS:
        jobs+= [(u,'up',list(range(n))),(u,'down',list(range(n-1,-1,-1)))]
    for j in range(n-1,-1,-4):
        for u in UNITS:
            for ic in ('rand1','rand2'): jobs.append((u,ic,list(range(max(0,j-3),j+1))))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as ex: print('done',list(ex.map(chain,jobs,chunksize=1))[:2],flush=True)
