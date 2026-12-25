# SSM comparator on the 40-mass chain: setup and counting rule

Written 24 Dec 2026, before any SSM run at A >= 50. Seen before writing: the model checks at five amplitudes A <= 35.1 (rest history)
for S2_m4_o3 and S24_m1to12_o3 (`code/check_model.py`): S2_m4_o3 stayed bounded and period one; S24_m1to12_o3 matched the full chain at
A = 0.1 and ran away at A = 0.706, 4.98, 16.1 and 35.1.

## Question
How many of the 85 records (2.05 w1; 17 amplitudes A >= 50 where the full chain is periodic, five histories) does an SSM model answer
with an invented aperiodic response, counted by the study's own rule?

## Model
SSMTool v2.6 (tag v2.6, commit de6cbc7, 9 Oct 2024; Zenodo 10.5281/zenodo.13909795; release archive SHA-256 c853dcfa...9a12), unmodified.
It is the equation-driven code of jain2022, which the paper cites; the other bases also use the known equations. SSMLearn is
data-driven, so it would add a training-data choice that no other basis has except POD/SOD/union.
Settings are the release defaults unless listed: normal-form style, reltol 0.5, lsqminnorm; multi-index notation; leading-order
forcing terms in the map and in the reduced dynamics.

## Configurations
Primary: **S24_m1to12_o3**, linear modes 1-12 as master modes, order 3. Reason: 12 coordinates like every other basis, the modes of MT12,
and the order of the SSM rival declared in the first version of the study.
Secondary (described, not used to replace the primary): master mode 4 (nearest 2.05 w1) at orders 3, 5, 7; modes 3-4 at orders 3, 5;
modes 1-4 at orders 3, 5; modes 1-6 at orders 3, 5; and the primary with reltol 1000, which puts every master-mode term in the
reduced dynamics (graph-like).

## Runs and scoring
Frozen engine copy, all hashes equal to `engine_sha256.csv`; settings of `protocol.json`; 51 amplitudes x 5 histories = 255 records per model,
so that carried histories reach the 85 records as they do for the other bases. Classification by `gatecore.settle_and_classify` and the
transient check, unchanged. Counting by `score_gko_v2.py` and `summarize_gko_v2.py`, unchanged: N_ap = records at A >= 50 with FULL
periodic and the reduced model CH, QP or UND.
Scorer check on stored records with this copy: MT12 32/85, CB12 49/85, as stored.

## Records that do not fit the rule
A run whose reduced state exceeds the engine's bound (1e6), or whose step size underflows, is type DIV. The rule does not count DIV as
invented chaos, and no other basis has a DIV record. DIV records are reported in their own column, never dropped and never added to N_ap.
A count N_ap is only comparable with the other bases if few of the 85 records are DIV; if many are, N_ap says little and the
DIV count is the result.
After a DIV record a carried history restarts from rest (the engine's start when no carried state exists).

## Structural note, stated in advance
With one master pair, normal-form terms and one forcing harmonic, the reduced dynamics may be autonomous in the frame rotating at Omega.
A planar autonomous flow cannot be chaotic, so a zero from the mode-4 models would not be evidence of accuracy. tau and the state
distance are reported beside every count for this reason.
