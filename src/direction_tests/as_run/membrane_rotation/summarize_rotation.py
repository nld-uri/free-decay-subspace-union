"""Track 5 summaries, computed only from records_scored.csv (re-read from disk).
Writes unit_summary.csv, family_ranges.csv, platform_check.csv, falsification_check.csv and summary_table.md."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
d = pd.read_csv(OUT / 'records_scored.csv')
d['is_P'] = d.full.astype(str).str.match(r'^P\d+$')
d['scored'] = d.score.notna()
d['spur'] = d.scored & (d.hi == 1) & d.is_P & d.red.isin(['CH', 'QP', 'UND'])
d['spur_ch'] = d.spur & (d.red == 'CH')

rows = []
for (case, unit), g in d.groupby(['case', 'unit'], sort=False):
    sc = g[g.scored]
    hp = sc[(sc.hi == 1) & sc.is_P]
    fa = sc[sc.full.isin(['CH', 'QP'])]
    errs = pd.to_numeric(g.err, errors='coerce').dropna()
    rows.append(dict(case=case, unit=unit, family=g.family.iloc[0], variant=g.variant.iloc[0], P=int(g.P.iloc[0]),
                     n_scored=len(sc), tau=sc.score.mean(), tau_lo=sc[sc.hi == 0].score.mean(), tau_hi=sc[sc.hi == 1].score.mean(),
                     n_hp_hi=len(hp), spur_rec=int(hp.red.isin(['CH', 'QP', 'UND']).sum()), spur_ch=int((hp.red == 'CH').sum()),
                     n_hp_amps=hp.j.nunique(), spur_amps=int(hp[hp.red.isin(['CH', 'QP', 'UND'])].j.nunique()),
                     n_realap=len(fa), realap_matched=int((fa.score == 1.0).sum()),
                     med_err=errs.median() if len(errs) else np.nan,
                     red_wall_sum_s=pd.to_numeric(g.red_wall_s, errors='coerce').sum()))
U = pd.DataFrame(rows)
U.to_csv(OUT / 'unit_summary.csv', index=False)

# family ranges over the P = 12 rotation variants (stored excluded: it equals 'native' up to platform noise)
fam_rows = []
for (case, fam), g in U[U.variant.isin(['native', 'active', 'nodal', 'gal', 'r1', 'r2', 'r3', 'r4', 'r5'])].groupby(['case', 'family']):
    fam_rows.append(dict(case=case, family=fam, n_variants=len(g), variants=' '.join(g.variant),
                         spur_amps_min=g.spur_amps.min(), spur_amps_max=g.spur_amps.max(),
                         spur_rec_min=g.spur_rec.min(), spur_rec_max=g.spur_rec.max(),
                         spur_ch_min=g.spur_ch.min(), spur_ch_max=g.spur_ch.max(),
                         tau_min=g.tau.min(), tau_max=g.tau.max(), tau_hi_min=g.tau_hi.min(), tau_hi_max=g.tau_hi.max(),
                         realap_min=g.realap_matched.min(), realap_max=g.realap_matched.max(), n_realap=g.n_realap.iloc[0]))
F = pd.DataFrame(fam_rows)
F.to_csv(OUT / 'family_ranges.csv', index=False)

# platform check: native rerun vs stored stage-2 record, type by type
pc = []
for case in ('M1', 'M2'):
    for fam in ('M10F2', 'M10S2', 'MT12', 'U12', 'POD12'):
        a = d[(d.case == case) & (d.unit == f'stored:{fam}')].set_index(['j', 'ic'])
        b = d[(d.case == case) & (d.unit == f'{fam}__native')].set_index(['j', 'ic'])
        if len(a) == 0 or len(b) == 0:
            continue
        m = a.join(b, lsuffix='_st', rsuffix='_nat')
        flips = m[m.red_st != m.red_nat]
        pc.append(dict(case=case, family=fam, n=len(m), type_flips=len(flips),
                       flips=' '.join(f'j{j}/{ic}:{r.red_st}->{r.red_nat}' for (j, ic), r in flips.iterrows())))
PC = pd.DataFrame(pc)
PC.to_csv(OUT / 'platform_check.csv', index=False)

# falsification check (predeclaration sections 3 and 4)
INV_RIVALS = {'stored:M9F3', 'stored:MD12', 'stored:FP12', 'stored:CB12', 'stored:BR12_so', 'stored:BR12_fo',
              'M11S2', 'M9S2', 'MT13', 'MT11'}
fc = []
for case in ('M1', 'M2'):
    Uc = U[U.case == case].set_index('unit')
    if 'M11F2' not in Uc.index:
        continue
    inv = Uc.loc[[u for u in INV_RIVALS if u in Uc.index]]
    m11 = Uc.loc['M11F2', 'spur_amps']; m9 = Uc.loc['M9F2', 'spur_amps'] if 'M9F2' in Uc.index else np.nan
    best_rival = inv.spur_amps.min(); best_rival_names = ' '.join(sorted(inv[inv.spur_amps == best_rival].index))
    F1 = not (m11 < best_rival)
    Fc = F[F.case == case].set_index('family')
    m10_max = Fc.loc['M10F2', 'spur_amps_max'] if 'M10F2' in Fc.index else np.nan
    rival_vals = {u: v for u, v in inv.spur_amps.items()}
    rival_vals.update({f'{f}(P=12 range min)': Fc.loc[f, 'spur_amps_min'] for f in ('U12', 'POD12', 'M10S2', 'MT12') if f in Fc.index})
    rmin = min(rival_vals.values()); rmin_names = ' '.join(sorted(k for k, v in rival_vals.items() if v == rmin))
    F2 = bool(m10_max >= rmin)
    strong = bool(m9 < best_rival)
    fc.append(dict(case=case, M11F2_spur_amps=m11, M9F2_spur_amps=m9, best_invariant_rival_spur_amps=best_rival,
                   best_invariant_rival=best_rival_names, F1_falsified=F1,
                   M10F2_range=f"{Fc.loc['M10F2', 'spur_amps_min']}-{m10_max}" if 'M10F2' in Fc.index else '',
                   best_rival_any=rmin, best_rival_any_names=rmin_names, F2_falsified=F2, M9F2_strictly_fewest=strong))
FC = pd.DataFrame(fc)
FC.to_csv(OUT / 'falsification_check.csv', index=False)

# markdown table
def fmt_unit(r):
    return (f"| {r.unit} | {r.P} | {r.spur_amps}/{r.n_hp_amps} | {r.spur_rec}/{r.n_hp_hi} | {r.spur_ch} | "
            f"{r.realap_matched}/{r.n_realap} | {r.tau:.3f} | {r.tau_hi:.3f} |")
lines = []
for case in ('M1', 'M2'):
    lines += [f'### Case {case}', '',
              'Rotation-invariant bases (single value):', '',
              '| basis | P | spurious amplitudes | spurious records | CH-only records | real aperiodic matched | tau | tau_hi |',
              '|---|---|---|---|---|---|---|---|']
    Uc = U[U.case == case]
    for u in ['M11F2', 'M9F2', 'stored:M9F3', 'stored:FP12', 'stored:BR12_so', 'stored:BR12_fo', 'stored:MD12', 'stored:CB12', 'M11S2', 'M9S2', 'MT13', 'MT11']:
        r = Uc[Uc.unit == u]
        if len(r):
            lines.append(fmt_unit(r.iloc[0]))
    lines += ['', 'Rotation-dependent bases at P = 12 (range over variants; stored stage-2 value in the last column):', '',
              '| basis | variants | spurious amplitudes | spurious records | CH-only records | real aperiodic matched | tau | tau_hi | stored: amps, records, tau |',
              '|---|---|---|---|---|---|---|---|---|']
    for fam in ('M10F2', 'M10S2', 'MT12', 'U12', 'POD12'):
        r = F[(F.case == case) & (F.family == fam)]
        s = Uc[Uc.unit == f'stored:{fam}']
        if len(r):
            r = r.iloc[0]; s = s.iloc[0]
            lines.append(f"| {fam} | {r.n_variants} | {r.spur_amps_min}-{r.spur_amps_max} | {r.spur_rec_min}-{r.spur_rec_max} | "
                         f"{r.spur_ch_min}-{r.spur_ch_max} | {r.realap_min}-{r.realap_max} of {r.n_realap} | {r.tau_min:.3f}-{r.tau_max:.3f} | "
                         f"{r.tau_hi_min:.3f}-{r.tau_hi_max:.3f} | {s.spur_amps}, {s.spur_rec}/{s.n_hp_hi}, {s.tau:.3f} |")
    lines.append('')
(OUT / 'summary_table.md').write_text('\n'.join(lines))
print('\n'.join(lines))
print(FC.to_string())
print(PC.to_string())
