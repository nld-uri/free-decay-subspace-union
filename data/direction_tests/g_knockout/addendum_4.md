# Addendum 4 to predeclaration.md (SHA-256 67d66a162439cc8f4a6a20bd8eacb0fa8e24e849031661d6f5b3328835f27220)

Written 7 Dec 2026, about 21:47 EST. Complete at this point: 18 of 21 new bases. Remaining: C2_R3 (68 of 255 records), KO_M9F3_g, KO_M9F3_Kig.

Cause: lead message. Tracks 1, 3, 4 and 5 are finished, so this track may use 4 single-threaded workers. The gate is unchanged: load1 <= 14, pause while load5 > 20.

Change (scheduling only): `run_gko_census_v2.py` was restarted with WORKERS = 4 on the remaining three bases. Existing record files are skipped. Numerics, protocol, scores, classes and rules are unchanged.
