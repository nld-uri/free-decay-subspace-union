"""Runs named census tasks through the unchanged ssm_census.chain (used to run queued tasks on idle cores; finished records are skipped).
Usage: python run_tasks.py UNIT:IC:J0-J1 ...   or UNIT (all tasks of the unit)"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); import ssm_census as C
for a in sys.argv[1:]:
    if ':' in a: u, ic, r = a.split(':'); lo, hi = map(int, r.split('-')); C.chain((u, ic, list(range(lo, hi + 1))))
    else: [C.chain(x) for x in C.jobs_for(a)]
print('done', sys.argv[1:], flush=True)
