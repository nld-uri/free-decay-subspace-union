# Addendum 2 to predeclaration.md (SHA-256 67d66a162439cc8f4a6a20bd8eacb0fa8e24e849031661d6f5b3328835f27220)

Written 7 Dec 2026, about 14:15 EST. Three of 21 bases complete (A1_m12, A1_R1; A1_R2 partial).

Cause: under the shared-machine load gate (a task starts only at 1-minute load <= 10; the load has sat at 10-17, once 167), one basis takes 35-60 min of wall time, so the 21 bases need roughly 12-20 h.

Change (order of computation only; protocol, scores, classes and falsification rules unchanged): the bases that decide the three falsifiers run before the remaining placebo seeds. New order after A1_R2: A1_R3; A3_Fm, A3_R1, A3_R2, A3_R3; P3_F; C2_gKg; KO_U12a; KO_FP12; P3_Fm, P3_R1, P3_R2, P3_R3; C2_R1, C2_R2, C2_R3; KO_M9F3_g, KO_M9F3_Kig.
Records already written are kept; the runner skips existing record files, so at most the record in progress at the restart is recomputed from the same initial state.
Interim result seen before this change: A1_m12 only (37 spurious records at 8 amplitudes); A1_R1 is complete but was not scored before this addendum.
