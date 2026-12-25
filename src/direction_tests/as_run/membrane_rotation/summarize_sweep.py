"""Track 5, addendum 02 summaries, computed only from records_scored.csv, unit_summary.csv and
sweep_geometry.csv (all re-read from disk). Writes sweep_table.csv, sweep_tests.csv, sweep_tolerance.csv,
sweep_cut_vs_complete.csv and sweep_table.md."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
geo = pd.read_csv(OUT / 'sweep_geometry.csv')
U = pd.read_csv(OUT / 'unit_summary.csv')
R = pd.read_csv(OUT / 'records_scored.csv', low_memory=False)
geo['src_unit'] = np.where(geo.reuse_from.notna() & (geo.reuse_from.astype(str) != ''), geo.reuse_from, geo.unit)
T = geo.merge(U, left_on=['case', 'src_unit'], right_on=['case', 'unit'], how='left', suffixes=('', '_u'))
T['P'] = T['P'].astype(int)
cols = ['case', 'family', 'P', 'src_unit', 'cuts_cluster', 'u_filled', 'n_scored', 'spur_amps', 'n_hp_amps', 'spur_rec', 'n_hp_hi',
        'spur_ch', 'realap_matched', 'n_realap', 'tau', 'tau_lo', 'tau_hi', 'med_err', 'e_x', 'e_g', 'e_b', 'res_g', 'res_Kinv_g', 'res_Kg']
T = T[cols].sort_values(['case', 'family', 'P'])
# mean state distance at the weakest amplitude (j = 0), the linear-limit check of track 4
sd0 = R[R.j == 0].groupby(['case', 'unit']).state_distance.mean().rename('sd_A10').reset_index()
T = T.merge(sd0, left_on=['case', 'src_unit'], right_on=['case', 'unit'], how='left').drop(columns='unit')
T.to_csv(OUT / 'sweep_table.csv', index=False)
complete = T.dropna(subset=['spur_amps'])
print('units with census:', len(complete), 'of', len(T))

FAMS = ['MT', 'MF3', 'MF2', 'MS2', 'MD', 'FP', 'CB', 'BRso', 'BRfo', 'U', 'POD']
PS = [10, 11, 12, 13, 14, 15, 16]
tests = []
for case in ('M1', 'M2'):
    S = T[T.case == case].pivot(index='family', columns='P', values='spur_amps').reindex(index=FAMS, columns=PS)
    if S.isna().any().any():
        tests.append(dict(case=case, status=f'incomplete: {int(S.isna().sum().sum())} of {S.size} cells missing'))
        continue
    fam_eff = S.mean(axis=1).max() - S.mean(axis=1).min()
    size_eff = S.mean(axis=0).max() - S.mean(axis=0).min()
    m12 = S[12].min(); lead12 = list(S.index[S[12] == m12])
    leader = lead12[0] if len(lead12) == 1 else None
    keeps = [P for P in PS if P != 12 and leader is not None and (S[P][leader] < S[P].drop(leader)).all()]
    med = S.median(axis=0)
    t3 = {P: bool(S.loc['MF2', P] <= med[P] and S.loc['MF3', P] <= med[P]) for P in PS}
    set_by_P = (size_eff >= fam_eff) and (len(keeps) < 3)
    set_by_dir = (fam_eff > size_eff) and all(t3.values())
    tests.append(dict(case=case, status='complete', family_effect=fam_eff, size_effect=size_eff,
                      P12_leader=' '.join(lead12) + ('' if leader else ' (tie)'), leader_keeps_strict_fewest_at=' '.join(map(str, keeps)),
                      n_keeps=len(keeps), T3_MF2_MF3_at_or_below_median=' '.join(f'P{P}:{int(v)}' for P, v in t3.items()),
                      supports_set_by_P=set_by_P, supports_set_by_directions=set_by_dir,
                      verdict='set by P' if set_by_P else ('set by directions' if set_by_dir else 'mixed')))
pd.DataFrame(tests).to_csv(OUT / 'sweep_tests.csv', index=False)

# cut versus cluster-complete sizes (descriptive)
cc = []
for (case, fam), g in T.dropna(subset=['spur_amps']).groupby(['case', 'family']):
    if fam in ('MT', 'MF2', 'MS2', 'MF3', 'MD', 'FP'):
        c, k = g[g.cuts_cluster == True], g[g.cuts_cluster == False]  # noqa: E712
        cc.append(dict(case=case, family=fam, P_cut=' '.join(map(str, c.P)), P_complete=' '.join(map(str, k.P)),
                       mean_spur_amps_cut=c.spur_amps.mean(), mean_spur_amps_complete=k.spur_amps.mean(),
                       mean_tau_cut=c.tau.mean(), mean_tau_complete=k.tau.mean()))
pd.DataFrame(cc).to_csv(OUT / 'sweep_cut_vs_complete.csv', index=False)

# tolerance disclosure (track 4 rule)
tol_rows = []
band = lambda x: (x >= 0.45) & (x <= 0.55)
for _, t in T.iterrows():
    if not (band(t.e_x) or (pd.notna(t.sd_A10) and band(t.sd_A10))):
        continue
    r = R[(R.case == t.case) & (R.unit == t.src_unit) & R.score.notna()]
    if len(r) == 0:
        continue
    gate = r.why.astype(str).str.startswith('no full counterpart (state distance') | (r.why == 'match')
    sdv = pd.to_numeric(r.state_distance, errors='coerce')
    for tol in (0.45, 0.50, 0.55):
        s = np.where(gate & sdv.notna(), (sdv <= tol).astype(float), r.score.astype(float))
        lo = (r.A < 100).values
        tol_rows.append(dict(case=t.case, family=t.family, P=t.P, unit=t.src_unit, e_x=t.e_x, sd_A10=t.sd_A10, STATE_TOL=tol,
                             tau=float(np.mean(s)), tau_lo=float(np.mean(s[lo])), tau_hi=float(np.mean(s[~lo])), n=len(r)))
pd.DataFrame(tol_rows).to_csv(OUT / 'sweep_tolerance.csv', index=False)

# markdown
lines = []
for case in ('M1', 'M2'):
    Tc = T[T.case == case]
    for metric, lab in (('spur_amps', 'spurious amplitudes'), ('spur_rec', 'spurious records'), ('tau', 'tau'), ('e_x', 'e_x at Omega')):
        piv = Tc.pivot(index='family', columns='P', values=metric).reindex(index=FAMS, columns=PS)
        cut = Tc.pivot(index='family', columns='P', values='cuts_cluster').reindex(index=FAMS, columns=PS)
        lines += [f'### Case {case}: {lab} (asterisk: the basis cuts a degenerate pair or depends on the pair member)', '',
                  '| family | ' + ' | '.join(f'P={P}' for P in PS) + ' |', '|---' * (len(PS) + 1) + '|']
        for f in FAMS:
            cells = []
            for P in PS:
                v = piv.loc[f, P]
                s = '' if pd.isna(v) else (f'{v:.3f}' if metric in ('tau', 'e_x') else f'{int(v)}')
                cells.append(s + ('*' if cut.loc[f, P] == True and s else ''))  # noqa: E712
            lines.append(f'| {f} | ' + ' | '.join(cells) + ' |')
        lines.append('')
(OUT / 'sweep_table.md').write_text('\n'.join(lines))
print(pd.DataFrame(tests).to_string())
