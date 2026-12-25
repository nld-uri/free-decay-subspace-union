"""v2 (addendum 1): adds n_dist_045_055 (records whose state distance lies in [0.45, 0.55]), max_state_dist, and tau recomputed
with the state tolerance at 0.45 and 0.55 (disclosure only; the frozen 0.5 is the scored value). Needs the state_dist column of score_gko_v2.py.
Summaries computed only from per-record CSV files (frozen-rule definitions as in score_new_units.summ):
tau = mean score over scored records; spurious aperiodic N_ap = records with A >= 50 where FULL is P<k> and the ROM is CH, QP or UND;
n_amp = number of distinct amplitudes carrying >= 1 such record. Usage: python summarize_gko.py OUT_CSV IN_CSV [IN_CSV ...]"""
import sys, csv, numpy as np
rows = [r for p in sys.argv[2:] for r in csv.DictReader(open(p))]
by = {}
for r in rows: by.setdefault(r['basis'], []).append(r)
with open(sys.argv[1], 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['basis', 'n_records', 'n_scored', 'tau', 'n_fullP_A50', 'N_ap', 'n_amp_ap', 'N_ch', 'n_amp_ch', 'amps_ap', 'full_aper_A50', 'real_aper_matched', 'tau_A50', 'med_p1_err', 'wall_h', 'n_dist_045_055', 'max_state_dist', 'tau_tol045', 'tau_tol055'])
    for b, rs in by.items():
        S = [float(r['score']) for r in rs if r['score'] != '']
        hi = [r for r in rs if float(r['A']) >= 50]
        hp = [r for r in hi if r['full_type'].startswith('P') and r['full_type'][1:].isdigit()]
        ap = [r for r in hp if r['rom_type'] in ('CH', 'QP', 'UND')]; ch = [r for r in hp if r['rom_type'] == 'CH']
        fa = [r for r in rs if r['full_type'] in ('CH', 'QP') and r['score'] != '']
        e = [float(r['p1_err']) for r in rs if r['p1_err'] != '']
        sd = [float(r['state_dist']) for r in rs if r.get('state_dist', '') != '']
        def tau_at(t): return np.mean([(1.0 if float(r['state_dist']) <= t else 0.0) if r.get('state_dist', '') != '' else float(r['score']) for r in rs if r['score'] != ''])
        w.writerow([b, len(rs), len(S), f"{np.mean(S):.4f}", len(hp), len(ap), len({r['j'] for r in ap}), len(ch), len({r['j'] for r in ch}),
                    ' '.join(str(j) for j in sorted({int(r['j']) for r in ap})), len(fa), sum(float(r['score']) == 1 for r in fa),
                    f"{np.mean([float(r['score']) for r in hi if r['score'] != '']):.4f}", f"{np.median(e):.4f}" if e else '', f"{sum(float(r['wall_s']) for r in rs if r['wall_s'] not in ('', 'nan')) / 3600:.3f}",
                    sum(0.45 <= x <= 0.55 for x in sd), f"{max(sd):.4f}" if sd else '', f"{tau_at(0.45):.4f}", f"{tau_at(0.55):.4f}"])
for r in csv.DictReader(open(sys.argv[1])): print(r['basis'], r['n_records'], r['tau'], f"{r['N_ap']}/{r['n_fullP_A50']}", 'amps', r['n_amp_ap'], 'CH', r['N_ch'], r['n_amp_ch'], 'realAp', f"{r['real_aper_matched']}/{r['full_aper_A50']}", 'wall_h', r['wall_h'], 'band', r['n_dist_045_055'], 'maxd', r['max_state_dist'])
