# Addendum 01 to predeclaration.md (sha256 b28db611dce17bf1be46bcf991df789911e8477fa9ee13915c0f8633a54e88c9)

Written 7 Dec 2026, after `frequency_rule_check.py` ran and before any census result of this track was scored. It adds one sensitivity analysis that was not predeclared; it changes nothing in the census protocol or the falsification criteria.

## What the predeclared rule gave

Rule (a) (combination resonance, |2 Omega - (w_i + w_j)| / (2 Omega) < 0.5 %, i <= j <= 13) excludes all three membrane candidates, because the membrane spectrum is dense (91 sums w_i + w_j with i <= j <= 13):
- 1.85 w1: nearest w1 + w8, relative deviation 0.0032;
- 2.05 w1: nearest 2 w4 (Omega within 0.019 % of w4, a primary resonance of mode 4), relative deviation 0.00019;
- 1.10 w7: nearest w8 + w9, relative deviation 0.0041.
As predeclared, the full-model-only rule therefore admits no candidate and does not select 1.85 w1. The 0.5 % tolerance was chosen before the deviations were computed; it proved too coarse to discriminate on this spectrum.

## Sensitivity (not predeclared)

1. Rule (b) applied to all three candidates without rule (a): FULL rest-history responses periodic at 10 of 12 probe strong amplitudes (1.85 w1), 10 of 12 (2.05 w1) and 11 of 12 (1.10 w7). Rule (b) selects 1.10 w7.
2. Rule (a) at a tighter tolerance of 0.1 % (closer to the chain's exclusion of exact midpoints) excludes only 2.05 w1; rule (b) then selects 1.10 w7.

Under both readings a full-model-only rule picks 1.10 w7, not 1.85 w1. Per finding R2-08, 1.10 w7 is the candidate at which M10S2 was periodic at all 18 probe amplitudes. This is reported, not re-run: a membrane census at 1.10 w7 is outside this track's budget.
