"""SENSITIVITY VARIANT (post hoc, disclosed): analyze_lev.py with adequate = the brief two-condition rule (no SG). Track 7: applies the predeclared rules (predeclaration.md, sections 4-6) to lev_summary.csv (written by summarize_lev.py from
per-record CSV files) and lev_geometry.csv. Reads only those two files. Writes lev_verdict_briefrule.csv and lev_tables_briefrule.md.
A basis that is not complete (255 records) is NOT_RUN and never enters a rule."""
import csv, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
S = {r['basis']: r for r in csv.DictReader(open(H / 'lev_summary.csv'))}
G = {r['basis']: r for r in csv.DictReader(open(H / 'lev_geometry.csv'))}
PARENT = {'A3': 'MT12', 'P3': 'POD12', 'C2': 'CB12'}
def arm(b):
    return 'P3' if ('P3' in b or b == 'POD12') else 'C2' if ('C2' in b or b == 'CB12') else 'A3'
def done(b): return b in S and int(S[b]['n_records']) == 255
def cls(b):
    if not done(b): return 'NOT_RUN'
    n, a = int(S[b]['N_ap']), int(S[b]['n_amp_ap'])
    return 'LOW' if (n <= 13 and a <= 3) else 'HIGH' if (n >= 20 and a >= 5) else 'MID'
def cls_amp(b):
    if not done(b): return 'NOT_RUN'
    a = int(S[b]['n_amp_ap']); return 'LOW' if a <= 3 else 'HIGH' if a >= 5 else 'MID'
def sg(b):   # sensitivity guard: >= 3 of 5 histories scored 1 at EACH full-model chaotic amplitude with A >= 50
    if not done(b): return None
    parts = [p.split(':') for p in S[b]['real_ap_A50_by_amp'].split()]
    return len(parts) == 2 and all(int(x.split('/')[0]) >= 3 for _, x in parts)
def tau_ok(b): return float(S[b]['tau_A50']) >= float(S[PARENT[arm(b)]]['tau_A50'])
def brief_adequate(b): return done(b) and cls(b) == 'LOW' and tau_ok(b)
def adequate(b): return done(b) and cls(b) == "LOW" and tau_ok(b)   # VARIANT: brief two-condition rule, no SG
def glike(b): return adequate(b)
def namp(b): return int(S[b]['n_amp_ap'])
def fclose(x, s):   # per-seed gap closure on n_amp, reference A3_R{s} (track-2 placebo) and M9F3 (family)
    a = namp(f'A3_R{s}'); return (a - namp(x)) / (a - namp('M9F3'))
def group(prefix):
    bs = [f'{prefix}{s}' for s in (1, 2, 3)]
    if not all(done(b) for b in bs): return 'NOT_RUN', {}
    f = {b: fclose(b, int(b[-1])) for b in bs}; c = {b: cls(b) for b in bs}
    if all(glike(b) for b in bs) and all(v >= 0.8 for v in f.values()): lab = 'carries'
    elif sum(c[b] == 'LOW' and not sg(b) for b in bs) >= 2: lab = 'suppression'
    elif sum(c[b] == 'HIGH' and f[b] <= 0.3 for b in bs) >= 2: lab = 'nothing'
    else: lab = 'partial'
    return lab, f
L3 = ['L3_A3_K', 'L3_A3_R1', 'L3_A3_R2', 'L3_A3_R3']
def l3group():
    if not all(done(b) for b in L3): return 'NOT_RUN'
    if sum(cls(b) == 'HIGH' for b in L3) >= 3: return 'HIGH'
    if sum(glike(b) for b in L3) >= 3: return 'G-like'
    return 'split'
ROT = [('ROT_M9F3', 'M9F3'), ('ROT_M10F2', 'M10F2'), ('ROT_KO_M9F3_Kig', 'KO_M9F3_Kig')]
def noise():
    if not all(done(r) for r, _ in ROT): return 'NOT_RUN'
    return 'ok' if all(cls(r) == cls(o) and abs(namp(r) - namp(o)) <= 1 for r, o in ROT) else 'exceeded'
l1, f1 = group('L1_A3_R'); pr, fp = group('PAIR_A3_R'); l3 = l3group(); nz = noise(); fg = cls('FG_A3')
flags = []
if not done('FG_A3') or l1 == 'NOT_RUN' or l3 == 'NOT_RUN': verdict = 'INCOMPLETE'
elif l3 == 'G-like': verdict = 'NEITHER NECESSARY (leverage-matched low bases reach the family level)'
elif l3 == 'split': verdict = 'UNRESOLVED (L3 group split)'
elif glike('FG_A3'):
    verdict = 'LEVERAGE SUFFICES'
    if l1 != 'carries': flags.append(f'random fill disagrees (L1 seed group: {l1})')
    if cls('KO_M9F3_Kig') == 'MID': flags.append('INCONSISTENCY: FG_A3 (g + modes) G-like while KO_M9F3_Kig (g + K g + modes) is MID')
else:
    grade = 'NONE' if (fg == 'HIGH' and l1 == 'nothing') else 'PARTIAL'
    verdict = f'BOTH NEEDED: leverage necessary, not sufficient ({grade})'
    if l1 == 'carries': flags.append('random fill disagrees (L1 seed group carries while FG_A3 is not G-like)')
    if (fg == 'LOW' and not sg('FG_A3')) or l1 == 'suppression': flags.append('SUPPRESSION: LOW spurious count without reproducing the real chaos')
if nz == 'exceeded': flags.append('NOISE FLOOR EXCEEDED: a rotated copy changed class or n_amp by > 1; one-class differences are within noise')
order = ['M9F3', 'M10F2', 'KO_M9F3_g', 'KO_M9F3_Kig', 'MD12', 'MT12', 'FG_A3', 'FKg_A3',
         'L1_A3_R1', 'L1_A3_R2', 'L1_A3_R3', 'A3_R1', 'A3_R2', 'A3_R3', 'PAIR_A3_R1', 'PAIR_A3_R2', 'PAIR_A3_R3',
         'L3_A3_K', 'L3_A3_R1', 'L3_A3_R2', 'L3_A3_R3', 'A3_Fm', 'L2_A3_loc', 'ROT_M9F3', 'ROT_M10F2', 'ROT_KO_M9F3_Kig',
         'DOSE_lev090', 'DOSE_lev099', 'DOSE_Kig01',
         'P3_F', 'POD12', 'L1_P3_n', 'L1_P3_R1', 'L1_P3_R2', 'L1_P3_R3', 'P3_R1', 'P3_R2', 'P3_R3', 'P3_Fm',
         'C2_gKg', 'CB12', 'L1_C2_R1', 'L1_C2_R2', 'L1_C2_R3', 'C2_R1', 'C2_R2', 'C2_R3', 'U12a', 'FP12', 'MD12']
order = list(dict.fromkeys(order))
cols = ['basis', 'arm', 'class', 'class_amp_only', 'N_ap', 'n_amp_ap', 'N_ch', 'real_ap_A50_rep', 'real_ap_A50_by_amp', 'SG', 'tau', 'tau_A50', 'parent', 'tau_A50_ge_parent',
        'brief_adequate', 'adequate_G_like', 'wrongP', 'wrongP_A50', 'simpl', 'simpl_A50', 'lev29', 'res_Kinv_g', 'res_g', 'res_Kg', 'e_static29', 'e_H29_29_h1', 'e_H29_21_h1', 'f_gap_closure']
out = []
for b in order:
    if not done(b): out.append({'basis': b, 'class': 'NOT_RUN'}); continue
    s, gm = S[b], G.get(b, {})
    fc = f1.get(b, fp.get(b, ''))
    out.append({'basis': b, 'arm': arm(b), 'class': cls(b), 'class_amp_only': cls_amp(b), 'N_ap': s['N_ap'], 'n_amp_ap': s['n_amp_ap'], 'N_ch': s['N_ch'],
                'real_ap_A50_rep': s['real_ap_A50_rep'], 'real_ap_A50_by_amp': s['real_ap_A50_by_amp'], 'SG': sg(b), 'tau': s['tau'], 'tau_A50': s['tau_A50'],
                'parent': PARENT[arm(b)], 'tau_A50_ge_parent': tau_ok(b), 'brief_adequate': brief_adequate(b), 'adequate_G_like': adequate(b),
                'wrongP': s['wrongP'], 'wrongP_A50': s['wrongP_A50'], 'simpl': s['simpl'], 'simpl_A50': s['simpl_A50'],
                'lev29': f"{float(gm['lev29']):.3f}" if gm else '', 'res_Kinv_g': f"{float(gm['res_Kinv_g']):.3f}" if gm else '', 'res_g': f"{float(gm['res_g']):.3f}" if gm else '',
                'res_Kg': f"{float(gm['res_Kg']):.3f}" if gm else '', 'e_static29': f"{float(gm['e_static29']):.2e}" if gm else '',
                'e_H29_29_h1': f"{float(gm['e_H29_29_h1']):.2e}" if gm else '', 'e_H29_21_h1': f"{float(gm['e_H29_21_h1']):.2e}" if gm else '',
                'f_gap_closure': f"{fc:+.2f}" if fc != '' else ''})
with open(H / 'lev_verdict_briefrule.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow(r) for r in out]
    w.writerow({'basis': 'VERDICT', 'class': verdict}); w.writerow({'basis': 'FLAGS', 'class': ' | '.join(flags) if flags else 'none'})
    w.writerow({'basis': 'L1_seed_group', 'class': l1}); w.writerow({'basis': 'PAIR_seed_group', 'class': pr}); w.writerow({'basis': 'L3_group', 'class': l3}); w.writerow({'basis': 'noise_floor', 'class': nz})
# rank correlation (descriptive, no p-values) of n_amp with geometric covariates over every complete basis with geometry
from scipy.stats import spearmanr
cb = [b for b in S if done(b) and b in G]
cor = {}
for k in ['lev29', 'res_g', 'res_Kinv_g', 'res_Kg', 'e_static29', 'e_H29_29_h1', 'e_H29_29_h2', 'e_H29_29_h3', 'e_H29_21_h1', 'e_H29_21_h2', 'e_H29_21_h3']:
    cor[k] = float(spearmanr([namp(b) for b in cb], [float(G[b][k]) for b in cb]).statistic)
with open(H / 'lev_tables_briefrule.md', 'w') as f:
    f.write(f"Verdict (rule engine): **{verdict}**\n\nFlags: {' | '.join(flags) if flags else 'none'}\n\n")
    f.write(f"L1 seed group: {l1} (f: {', '.join(f'{k} {v:+.2f}' for k, v in f1.items())}); PAIR seed group: {pr} (f: {', '.join(f'{k} {v:+.2f}' for k, v in fp.items())}); L3 group: {l3}; noise floor: {nz}\n\n")
    show = ['basis', 'class', 'N_ap', 'n_amp_ap', 'real_ap_A50_by_amp', 'SG', 'tau', 'tau_A50', 'brief_adequate', 'adequate_G_like', 'wrongP', 'simpl', 'lev29', 'res_Kinv_g', 'res_g', 'res_Kg', 'e_static29', 'f_gap_closure']
    f.write('| ' + ' | '.join(show) + ' |\n|' + '---|' * len(show) + '\n')
    for r in out: f.write('| ' + ' | '.join(str(r.get(k, '')) for k in show) + ' |\n')
    f.write(f"\nSpearman rank correlation of n_amp with covariates over {len(cb)} complete bases (descriptive): " + ', '.join(f'{k} {v:+.2f}' for k, v in cor.items()) + '\n')
print(verdict, '|', flags, '| L1', l1, f1, '| PAIR', pr, fp, '| L3', l3, '| noise', nz)
