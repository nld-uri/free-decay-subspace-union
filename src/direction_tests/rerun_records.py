"""Recompute stored records of the direction tests with the archived engine and compare the response types.

Usage:  python src/direction_tests/rerun_records.py [BASIS:HISTORY:J ...]
BASIS is a key of g_knockout/gko_bases.npz or leverage_placebo/lev_bases.npz; HISTORY is rest, rand1 or rand2 (the carried
histories up and down need the whole amplitude chain); J is the amplitude index 0-50. Default: four records, one per arm type.
State vector of the reduced model: z = [q; dq/dt], x = Q q, with Q the 40 x 12 orthonormal basis. Nothing is written."""
import os, sys
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[k] = '1'
import pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as PT
import csv, numpy as np
sys.path.insert(0, str(PT.ENGINE_CODE)); import engine as E; gc = E.gc
D = PT.DIRECTIONS; SRC = {}; ST = {}
for sub, f in (('g_knockout', 'gko_bases.npz'), ('leverage_placebo', 'lev_bases.npz')):
    Z = np.load(D / sub / f); SRC.update({k: Z[k] for k in Z.files})
    for r in csv.DictReader(open(D / sub / 'new_records.csv')): ST[r['basis'], r['ic'], int(r['j'])] = r['rom_type']
bad = 0; full = E.model('FULL')[0]
for a in sys.argv[1:] or ['A3_R1:rest:40', 'KO_M9F3_g:rest:44', 'FG_A3:rest:42', 'P3_F:rest:46']:
    b, ic, j = a.split(':'); j = int(j)
    if ic in ('up', 'down'): sys.exit('up and down are carried histories; use rest, rand1 or rand2')
    rom = gc.galerkin_rom(full, SRC[b]); r, _ = E.census_record(rom, rom.Phi, ic, j, E.initial(rom.Phi, ic, j))
    s = ST[b, ic, j]; bad += r['type'] != s; print(f"{b:14s} {ic:5s} A = {E.GRID[j]:7.1f}  recomputed {r['type']:4s} stored {s:4s} {'ok' if r['type'] == s else 'DIFFERENT'}", flush=True)
sys.exit(1 if bad else 0)
