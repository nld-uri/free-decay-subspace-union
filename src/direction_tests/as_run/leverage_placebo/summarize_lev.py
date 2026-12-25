"""Track 7 summary (leverage-matched placebo). Reads only per-record CSV files written by the frozen scorer wrapper
(score_lev.py = score_gko_v2.py of track 2 with paths changed; same columns). One row per basis.
Frozen-rule definitions (as summarize_gko_v2.py): tau = mean record score over scored records; N_ap = records with A >= 50
where FULL is P<k> and the reduced model is CH, QP or UND; n_amp_ap = distinct amplitudes carrying >= 1 such record.
Companion measures (predeclared in predeclaration.md, section 4):
  tau_A50            mean record score over scored records with A >= 50
  real_ap_A50        number of FULL aperiodic records (CH or QP) with A >= 50 (10 on this chain)
  real_ap_A50_rep    of those, records scored 1 by the frozen rule (same class, same branch)
  real_ap_all, real_ap_all_rep   same over every amplitude (12 scored records)
  wrongP, wrongP_A50 records where FULL is P<k> and the reduced model is P<m>, m != k, both periods <= 7 (scorer's periodic classes)
  simpl, simpl_A50   records where FULL is CH or QP and the reduced model is P<m> (m <= 7)
  real_ap_A50_by_amp per amplitude index j with FULL aperiodic records at A >= 50: 'j:reproduced/total' (space separated)
Usage: python summarize_lev.py OUT_CSV IN_CSV [IN_CSV ...]"""
import sys, csv, numpy as np
def per(t):
    return int(t[1:]) if t.startswith('P') and t[1:].isdigit() else None
rows = [r for p in sys.argv[2:] for r in csv.DictReader(open(p))]
by = {}
for r in rows: by.setdefault(r['basis'], []).append(r)
cols = ['basis', 'n_records', 'n_scored', 'tau', 'tau_A50', 'n_fullP_A50', 'N_ap', 'n_amp_ap', 'N_ch', 'n_amp_ch', 'amps_ap',
        'real_ap_A50', 'real_ap_A50_rep', 'real_ap_all', 'real_ap_all_rep', 'wrongP', 'wrongP_A50', 'simpl', 'simpl_A50',
        'real_ap_A50_by_amp', 'n_dist_045_055', 'max_state_dist', 'tau_tol045', 'tau_tol055', 'wall_h']
with open(sys.argv[1], 'w', newline='') as f:
    w = csv.writer(f); w.writerow(cols)
    for b, rs in by.items():
        sc = [r for r in rs if r['score'] != '']; S = [float(r['score']) for r in sc]
        hi = [r for r in rs if float(r['A']) >= 50]; his = [r for r in hi if r['score'] != '']
        hp = [r for r in hi if per(r['full_type']) is not None]
        ap = [r for r in hp if r['rom_type'] in ('CH', 'QP', 'UND')]; ch = [r for r in hp if r['rom_type'] == 'CH']
        fa = [r for r in sc if r['full_type'] in ('CH', 'QP')]; fa50 = [r for r in fa if float(r['A']) >= 50]
        wp = [r for r in rs if per(r['full_type']) is not None and per(r['rom_type']) is not None and per(r['full_type']) <= 7 and per(r['rom_type']) <= 7 and per(r['full_type']) != per(r['rom_type'])]
        si = [r for r in rs if r['full_type'] in ('CH', 'QP') and per(r['rom_type']) is not None and per(r['rom_type']) <= 7]
        sd = [float(r['state_dist']) for r in rs if r.get('state_dist', '') != '']
        def tau_at(t): return np.mean([(1.0 if float(r['state_dist']) <= t else 0.0) if r.get('state_dist', '') != '' else float(r['score']) for r in sc])
        A50 = lambda L: sum(float(r['A']) >= 50 for r in L)
        w.writerow([b, len(rs), len(S), f"{np.mean(S):.4f}", f"{np.mean([float(r['score']) for r in his]):.4f}", len(hp), len(ap), len({r['j'] for r in ap}),
                    len(ch), len({r['j'] for r in ch}), ' '.join(str(j) for j in sorted({int(r['j']) for r in ap})),
                    len(fa50), sum(float(r['score']) == 1 for r in fa50), len(fa), sum(float(r['score']) == 1 for r in fa),
                    len(wp), A50(wp), len(si), A50(si),
                    ' '.join(f"{j}:{sum(float(r['score']) == 1 for r in fa50 if int(r['j']) == j)}/{sum(int(r['j']) == j for r in fa50)}" for j in sorted({int(r['j']) for r in fa50})), sum(0.45 <= x <= 0.55 for x in sd), f"{max(sd):.4f}" if sd else '',
                    f"{tau_at(0.45):.4f}", f"{tau_at(0.55):.4f}",
                    f"{sum(float(r['wall_s']) for r in rs if r['wall_s'] not in ('', 'nan')) / 3600:.3f}"])
