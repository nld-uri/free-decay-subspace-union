# Declaration before the P = 12 census (union-basis ND paper)

Date: 2026-11-13T19:46:55Z

- Basis rule: every tracked window of resonances 1, 3, 4, 5 (no energy or frequency filter, no padding). Per-mode SVD of S_m at relative 1e-3, then SVD of the stacked orthonormal family bases; keep union singular values above 1e-6 (absolute). Result: U12a (P = 12).
- Choice made after the rest-start ladder screen (ladder_summary.md): 1e-6 lies mid-gap in the largest separation of the union spectrum (8.2e-6 to 4.5e-8, a factor of 182) and gave the best rest-start record agreement. The selection is therefore informed by the rest history (1 of 5).
- Comparators at P = 12: MT12, MD12, POD12 (leading 12 columns of the study's nested MT15, MD15, POD15; POD of the same accepted decay).
- Protocol: the revised study's frozen census engine and protocol (protocol.json sha256 b2ad9bb11564d7745f222592dcbf3b0ded13632f28524acae2838dbebbe0e9e6), five histories (up, down, rest, rand1, rand2) x 51 amplitudes. The 204 rest records of the screen are reused unchanged.
- Scoring: the study's record_score, pointwise_error and bands (tau win 0.10 / tie 0.05; error ratio 0.5 / 2 win/loss, 0.8-1.25 tie), against the five-history FULL census. No rule is changed after this point.
- Bases file: ladder_bases.npz sha256 58e2e9139f2b9059d0459ecff9f146ffaa89a904685e911d239f89b672ca1eaf
