# Addendum 3 to predeclaration.md (SHA-256 67d66a162439cc8f4a6a20bd8eacb0fa8e24e849031661d6f5b3328835f27220)

Written 7 Dec 2026, about 17:12 EST. Complete at this point: A1_m12, A1_R1, A1_R2, A1_R3, A3_Fm; A3_R1 partial (153 of 255).

Cause: lead ruling for all tracks (David gave the machine for the night): the load-10 gate starves because the tracks' own ten single-threaded workers hold the 1-minute load near 10. Raise the gate to 1-minute load <= 14; pause if the load stays above 20 for more than 5 minutes; same worker counts (this track 2), all single-threaded.

Change (scheduling only; numerics, protocol, scores, classes and falsification rules unchanged): `run_gko_census_v2.py` = `run_gko_census.py` with the gate "start a task only when load1 <= 14 and load5 <= 20" (the 5-minute average implements the sustained-load pause). The runner was stopped and restarted on the remaining bases in the order of addendum 2; existing record files are skipped.
