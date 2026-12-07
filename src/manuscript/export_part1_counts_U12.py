"""Export the counts added in the Part 1 pre-submission revision (7 Dec 2026).

Reads stored results only (no integration):
  * chain census rows at 2.05 w1 and at the two further frequencies
    (apriori_comparator_2026-11-16/apriori_scores.json, apriori_transfer_scores.json),
  * membrane census records (stage2_fe_beam_2026-12-06/census_M1, census_M2, *.pkl),
  * stored P1 continuation traces at 2.05 w1 (the pickles that
    stage1_mechanisms_2026-12-06/run_1c_exact_continuation.py Part A reads),
  * Stage 1C Part B shooting summaries (results_1c_exact_continuation.json),
  * Stage 1B noise results (results_1b_noise_blind.json),
  * the membrane frequency probe (calibration_membrane_probe.json).

Writes (all in the manuscript folder):
  part1_counts.csv            every computed number, one row per quantity
  part1_amplitudes.csv        spurious records and amplitudes per basis and case
  part1_lostp1.csv            per-amplitude cross-tab of spurious records and stable P1
  part1_macros.tex            LaTeX macros read by union_basis_JSV.tex
  tables/partb_stability.tex  stable-P1 agreement at the two further frequencies

Rules reproduced from the stored-result writers:
  spurious aperiodic (chain): A >= 50, full model periodic (any period), reduced CH, QP or UND;
    record counts are checked against the stored 'aper' counts.
  spurious aperiodic (membrane): A >= 100, full model P<k>, reduced CH, QP or UND, full UND excluded;
    record counts are checked against results_stage2.json 'spur'.
  stable P1 at an amplitude: any trace passes the amplitude between two linearly stable points
    (the nearer point alone within 5 % of the segment ends), as eval_branches_at_A in
    run_1c_exact_continuation.py; the 19 census amplitudes with A >= 50 are compared.
"""
import csv
import json
import pickle
from pathlib import Path

import numpy as np

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths as PT

ROOT = PT.out('manuscript'); PT.out('manuscript', 'tables'); PB = PT.PB
AP = PB / 'apriori_comparator_2026-11-16'
S1 = PT.STAGE1
S2 = PT.STAGE2

CHAIN = {'M9F3': 'KRY12b', 'M10F2': 'KRY12a', 'FP12': 'LP12', 'U12a': 'U12a', 'M10U2': 'SHB12',
         'MD12': 'MD12', 'M10S2': 'MC12', 'CB12': 'CB12', 'POD12': 'POD12', 'SOD12': 'SOD12', 'MT12': 'MT12'}
MACRO = {'M9F3': 'MNineFThree', 'M10F2': 'MTenFTwo', 'FP12': 'FPTwelve', 'U12a': 'UTwelveA', 'U12': 'UTwelve',
         'M10U2': 'MTenUTwo', 'MD12': 'MDTwelve', 'M10S2': 'MTenSTwo', 'CB12': 'CBTwelve', 'POD12': 'PODTwelve',
         'SOD12': 'SODTwelve', 'MT12': 'MTTwelve', 'BR12_so': 'BRso', 'BR12_fo': 'BRfo'}
NUM = {0: 'Zero', 1: 'One', 2: 'Two', 3: 'Three'}
PERIODIC = lambda t: t.startswith('P') and t[1:].isdigit()
APER = ('CH', 'QP', 'UND')
CONT = {
    'FULL': PB / 'bundle_svd_check_2026-11-12/shadow_study/results/continuation/FULL/continuation.pkl',
    'U12a': PB / 'bundle_svd_check_2026-11-12/shadow_study/results/continuation/U12a/continuation.pkl',
    'MD12': PB / 'bundle_svd_check_2026-11-12/shadow_study/results/continuation/MD12/continuation.pkl',
    'MT12': PB / 'bundle_svd_check_2026-11-12/shadow_study/results/continuation/MT12/continuation.pkl',
    'POD12': PB / 'bundle_svd_check_2026-11-12/shadow_study/results/continuation/POD12/continuation.pkl',
    'SOD12': PB / 'sod_comparator_2026-11-15/shadow_swaps/results/continuation/SOD12/continuation.pkl',
    'M9F3': AP / 'shadow_apriori/results/continuation/KRY12b/continuation.pkl',
    'M10F2': AP / 'shadow_apriori/results/continuation/KRY12a/continuation.pkl',
    'FP12': AP / 'shadow_apriori/results/continuation/LP12/continuation.pkl',
    'CB12': AP / 'shadow_apriori/results/continuation/CB12/continuation.pkl',
    'M10S2': AP / 'shadow_apriori/results/continuation/MC12/continuation.pkl',
}

rows_out = []      # (quantity, value, source)


def put(q, v, src):
    rows_out.append((q, v, src))
    return v


def spurious_chain(rows, a_hi=50.0):
    sp = [r for r in rows if r['A'] >= a_hi and PERIODIC(r['full']) and r['red'] in APER]
    return sp, sorted({r['j'] for r in sp})


def stable_at(branches, At):
    """Coverage and any-trace-stable flag at amplitude At (rule of eval_branches_at_A)."""
    covered, stab = False, False
    for b in branches:
        A = np.asarray(b['A'], float)
        if len(A) < 2:
            continue
        st = np.asarray(b['stable'], bool)
        lo, hi = np.minimum(A[:-1], A[1:]), np.maximum(A[:-1], A[1:])
        for i in np.where((lo <= At) & (At <= hi))[0]:
            covered = True
            d = A[i + 1] - A[i]
            t = 0.0 if abs(d) < 1e-14 else (At - A[i]) / d
            ok = bool(st[i] and st[i + 1]) if 0.05 < t < 0.95 else bool(st[i if t <= 0.5 else i + 1])
            stab = stab or ok
    return covered, stab


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    # average ranks for ties
    def avg(v, r):
        v = np.asarray(v, float); out = r.copy()
        for val in np.unique(v):
            m = v == val
            out[m] = r[m].mean()
        return out
    rx, ry = avg(x, rx), avg(y, ry)
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    macros = ['% Generated by src/manuscript/export_part1_counts_U12.py from stored results; do not edit by hand.']
    add = lambda k, v: macros.append(f'\\newcommand{{\\{k}}}{{{v}}}')
    amp_rows = []

    # ---- 1. Chain: spurious records and amplitudes, 2.05 w1 and the two further frequencies ----
    S = json.load(open(AP / 'apriori_scores.json'))
    T = json.load(open(AP / 'apriori_transfer_scores.json'))
    full_hi = sorted({r['j'] for r in S['KRY12b']['rows'] if r['A'] >= 50 and PERIODIC(r['full'])})
    n_full_hi_amp = put('chain_w1_full_periodic_amplitudes_A50', len(full_hi), 'apriori_scores.json rows')
    n_full_hi_rec = sum(1 for r in S['KRY12b']['rows'] if r['A'] >= 50 and PERIODIC(r['full']))
    assert n_full_hi_rec == S['KRY12b']['all']['n_fullP_A50'], (n_full_hi_rec, S['KRY12b']['all']['n_fullP_A50'])
    put('chain_w1_full_periodic_records_A50', n_full_hi_rec, 'apriori_scores.json rows')
    add('AmpNfullP', str(n_full_hi_amp))
    spur_amp_w1 = {}
    for name, key in CHAIN.items():
        sp, amps = spurious_chain(S[key]['rows'])
        assert len(sp) == S[key]['all']['aper'], (name, len(sp), S[key]['all']['aper'])
        spur_amp_w1[name] = amps
        put(f'chain_w1_{name}_spurious_records', len(sp), 'apriori_scores.json')
        put(f'chain_w1_{name}_spurious_amplitudes', len(amps), 'apriori_scores.json')
        amp_rows.append(('chain', '2.05w1', name, len(sp), len(amps), ' '.join(f"{S[key]['rows'][[r['j'] for r in S[key]['rows']].index(j)]['A']:.1f}" for j in amps)))
        add(f'AmpSp{MACRO[name]}', str(len(amps)))
    std = ['MD12', 'M10S2', 'CB12', 'POD12', 'SOD12', 'MT12']
    lo = min(std, key=lambda u: len(spur_amp_w1[u]) * 1000 + 0)
    add('AmpStdSpMin', str(min(len(spur_amp_w1[u]) for u in std)))
    add('AmpStdSpMax', str(max(len(spur_amp_w1[u]) for u in std)))
    put('chain_w1_std_spurious_amplitudes_min', min(len(spur_amp_w1[u]) for u in std), 'derived')
    put('chain_w1_std_spurious_amplitudes_max', max(len(spur_amp_w1[u]) for u in std), 'derived')
    for fq, z in (('w3', 'Three'), ('w2', 'Two')):
        fh = sorted({r['j'] for r in T[fq]['KRY12b']['rows'] if r['A'] >= 50 and PERIODIC(r['full'])})
        put(f'chain_{fq}_full_periodic_amplitudes_A50', len(fh), 'apriori_transfer_scores.json')
        add(f'AmpNfullP{z}', str(len(fh)))
        for name, key in CHAIN.items():
            if key not in T[fq]:
                continue
            sp, amps = spurious_chain(T[fq][key]['rows'])
            ref = T[fq][key].get('aper', T[fq][key].get('spur'))
            assert len(sp) == ref, (fq, name, len(sp), ref)
            put(f'chain_{fq}_{name}_spurious_records', len(sp), 'apriori_transfer_scores.json')
            put(f'chain_{fq}_{name}_spurious_amplitudes', len(amps), 'apriori_transfer_scores.json')
            amp_rows.append(('chain', fq, name, len(sp), len(amps), ''))
            add(f'AmpSp{MACRO[name]}{z}', str(len(amps)))

    # ---- 2. Membrane: spurious records and amplitudes, Cases M1 and M2 ----
    R2 = json.load(open(S2 / 'results_stage2.json'))
    a_hi = float(R2['protocol']['A_hi'])
    for case, cz in (('M1', 'One'), ('M2', 'Two')):
        cdir = S2 / f'census_{case}'
        load = lambda u: {(r['j'], r['ic']): r for r in
                          (pickle.load(open(p, 'rb'))['record'] for p in sorted((cdir / u).glob('*.pkl')))}
        full = load('FULL')
        hp = [k for k, r in full.items() if r['A'] >= a_hi and PERIODIC(r['type'])]
        n_amp_full = len({k[0] for k in hp})
        put(f'membrane_{case}_full_periodic_amplitudes_hi', n_amp_full, f'census_{case}/FULL')
        add(f'Mem{cz}AmpNHpHi', str(n_amp_full))
        for u in R2['scores'][case]['units']:
            red = load(u)
            sp = [k for k in hp if red[k]['type'] in APER]
            assert len(sp) == R2['scores'][case]['units'][u]['spur'], (case, u, len(sp))
            amps = sorted({k[0] for k in sp})
            put(f'membrane_{case}_{u}_spurious_records', len(sp), f'census_{case}/{u}')
            put(f'membrane_{case}_{u}_spurious_amplitudes', len(amps), f'census_{case}/{u}')
            amp_rows.append(('membrane', case, u, len(sp), len(amps),
                             ' '.join(f"{full[(j, 'rest')]['A']:.1f}" for j in amps)))
            add(f'Mem{cz}{MACRO[u]}AmpSp', str(len(amps)))

    # ---- 3. Lost stable P1 against spurious amplitudes, 2.05 w1 (finding C2-01) ----
    grid = sorted({(r['j'], r['A']) for r in S['KRY12b']['rows'] if r['j'] >= 32})
    assert len(grid) == 19
    br = {u: pickle.load(open(p, 'rb'))['branches'] for u, p in CONT.items()}
    full_st = {j: stable_at(br['FULL'], A) for j, A in grid}
    n_full_stable = sum(1 for j, _ in grid if full_st[j] == (True, True))
    C1 = json.load(open(S1 / 'results_1c_exact_continuation.json'))
    assert n_full_stable == C1['part_a']['units']['U12a']['grid19']['n_full_stable'], n_full_stable
    put('lostp1_full_stable_amplitudes_of19', n_full_stable, 'continuation pickles')
    cats = {'lost': 0, 'fullnone': 0, 'keeps': 0, 'uncov': 0}
    lost_rows = []
    per_basis = {}
    for u in ['M9F3', 'M10F2', 'FP12', 'U12a', 'MD12', 'M10S2', 'CB12', 'POD12', 'SOD12', 'MT12']:
        n_lost_all = 0
        for j, A in grid:
            fc, fs = full_st[j]
            rc, rs = stable_at(br[u], A)
            if fc and fs and rc and not rs:
                n_lost_all += 1
        stored = C1['part_a']['units'][CHAIN[u]]['grid19']['n_spurious_unst']
        assert n_lost_all == stored, (u, n_lost_all, stored)
        per_basis[u] = {'lost_all': n_lost_all, 'spur_amp': len(spur_amp_w1[u]), 'spur_rec': S[CHAIN[u]]['all']['aper']}
        for j in spur_amp_w1[u]:
            A = dict(grid)[j]
            fc, fs = full_st[j]
            rc, rs = stable_at(br[u], A)
            if not (fc and fs):
                c = 'fullnone'
            elif not rc:
                c = 'uncov'
            elif rs:
                c = 'keeps'
            else:
                c = 'lost'
            cats[c] += 1
            lost_rows.append((u, f'{A:.1f}', int(fc and fs), int(rc), int(rs), c))
    n_inst = sum(cats.values())
    put('lostp1_spurious_amplitude_instances', n_inst, 'derived')
    for c, v in cats.items():
        put(f'lostp1_{c}', v, 'derived')
    add('LostNinst', str(n_inst)); add('LostLost', str(cats['lost'])); add('LostFullNone', str(cats['fullnone']))
    add('LostKeeps', str(cats['keeps'])); add('LostUncov', str(cats['uncov']))
    add('LostNbases', str(len(per_basis)))
    for u in ('U12a', 'M9F3'):
        ov = sum(1 for r in lost_rows if r[0] == u and r[5] == 'lost')
        put(f'lostp1_{u}_overlap', ov, 'derived')
        assert ov == 0, (u, ov)        # text: no spurious amplitude of U12a or M9F3 lies where a stable P1 solution was lost
        add(f'LostOverlap{MACRO[u]}', str(ov))
        add(f'LostSpAmp{MACRO[u]}', str(per_basis[u]['spur_amp']))
    rho = spearman([per_basis[u]['lost_all'] for u in per_basis], [per_basis[u]['spur_rec'] for u in per_basis])
    put('lostp1_spearman_lost_vs_spurious_records_10bases', round(rho, 4), 'derived')
    add('LostSpearman', f'{rho:.2f}')

    # ---- 4. Part B stable-P1 table at the two further frequencies (finding C1-05) ----
    pb = C1['part_b']
    order = [('M9F3', 'KRY12b'), ('U12a', 'U12a'), ('POD12', 'POD12'), ('MD12', 'MD12'),
             ('M10S2', 'MC12'), ('CB12', 'CB12'), ('M10U2', 'SHB12')]
    lines = [r'\begin{tabular}{@{}lrrrrrr@{}}', r'\toprule',
             r' & \multicolumn{3}{c}{$1.03\,\omega_3$} & \multicolumn{3}{c}{$1.03\,\omega_2$}\\'
             r'\cmidrule(lr){2-4}\cmidrule(l){5-7}',
             r'Basis & Covered & Agree & Lost & Covered & Agree & Lost\\\midrule']
    for fq in ('w3', 'w2'):
        f = pb[fq]['FULL']['grid19']
        assert f['frac_stable'] == 1.0   # full model stable wherever covered, so paired = n_full_stable
        put(f'partb_{fq}_FULL_covered', f['n_covered'], 'results_1c_exact_continuation.json')
    for name, key in order:
        cells = []
        for fq in ('w3', 'w2'):
            if key not in pb[fq]:
                cells += ['--', '--', '--']
                put(f'partb_{fq}_{name}', 'not run', 'results_1c_exact_continuation.json')
                continue
            g = pb[fq][key]['grid19']
            paired = g['n_full_stable']
            agree = int(round(g['stab_agree'] * paired))
            assert abs(agree / paired - g['stab_agree']) < 1e-12
            put(f'partb_{fq}_{name}_covered', g['n_covered'], 'results_1c_exact_continuation.json')
            put(f'partb_{fq}_{name}_paired', paired, 'derived')
            put(f'partb_{fq}_{name}_agree', agree, 'derived')
            put(f'partb_{fq}_{name}_lost', g['n_spurious_unst'], 'results_1c_exact_continuation.json')
            cells += [f"{g['n_covered']} of {g['n_points']}", f'{agree} of {paired}', f"{g['n_spurious_unst']} of {paired}"]
        lines.append(f'{name} & ' + ' & '.join(cells) + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (ROOT / 'tables/partb_stability.tex').write_text('\n'.join(lines) + '\n')
    for fq, z in (('w3', 'Three'), ('w2', 'Two')):
        add(f'PartBFullCov{z}', str(pb[fq]['FULL']['grid19']['n_covered']))
    add('PartBNgrid', str(pb['w3']['FULL']['grid19']['n_points']))

    # ---- 5. Noise census bases (finding C1-03) ----
    N = json.load(open(S1 / 'results_1b_noise_blind.json'))
    for key, z in (('140dB', 'OneForty'), ('120dB', 'OneTwenty')):
        tr = [t for t in N['noise_geometry'][key]['trials'] if t['seed'] == 0][0]
        put(f'noise_{key}_seed0_rank_1e6', tr['rank_1e6'], 'results_1b_noise_blind.json')
        put(f'noise_{key}_seed0_P', tr['P'], 'results_1b_noise_blind.json')
        add(f'SnrSeed{z}Rank', str(tr['rank_1e6']))
        add(f'SnrSeed{z}P', str(tr['P']))
        ranks = sorted(t['rank_1e6'] for t in N['noise_geometry'][key]['trials'])
        put(f'noise_{key}_ranks_all_seeds', ' '.join(map(str, ranks)), 'results_1b_noise_blind.json')
    cl = N['rest_census_scores']['clean']
    add('CleanRestFull', str(cl['full_matches'])); add('CleanRestN', str(cl['n_scored']))
    put('clean_rest_full_matches', cl['full_matches'], 'results_1b_noise_blind.json')
    put('clean_rest_n_scored', cl['n_scored'], 'results_1b_noise_blind.json')
    add('StoredRestTauU', f"{S['U12a']['rest']['tau']:.3f}")
    # 140 dB against clean, as records and amplitudes. The noise census uses the rest history: one record per
    # amplitude, so among its full-periodic records at A >= 50 the spurious amplitudes are the spurious records.
    rest_hp = [r for r in S['U12a']['rows'] if r['ic'] == 'rest' and r['A'] >= 50 and PERIODIC(r['full'])]
    assert len(rest_hp) == len({r['j'] for r in rest_hp}) == cl['n_hp_A50'] == N['rest_census_scores']['snr_140']['n_hp_A50']
    add('AmpRestNHp', str(len(rest_hp))); put('noise_rest_full_periodic_amplitudes_A50', len(rest_hp), 'apriori_scores.json rows')
    for key, z in (('clean', 'Clean'), ('snr_140', 'SnrOneForty')):
        v = N['rest_census_scores'][key]['spur_ap']
        put(f'noise_{key}_spurious_records_A50', v, 'results_1b_noise_blind.json')
        put(f'noise_{key}_spurious_amplitudes_A50', v, 'equal to records (one rest record per amplitude)')
        add(f'AmpRest{z}Spur', str(v))
    assert N['rest_census_scores']['snr_140']['spur_ap'] <= cl['spur_ap']   # text: the spurious count does not rise at 140 dB
    put('stored_U12a_rest_tau', round(S['U12a']['rest']['tau'], 4), 'apriori_scores.json')

    # ---- 6. Membrane frequency probe (findings R1-05, R2-08) ----
    pr = json.load(open(S2 / 'calibration_membrane_probe.json'))
    keys = list(pr['probe'])
    put('membrane_probe_frequencies', ' '.join(keys), 'calibration_membrane_probe.json')
    put('membrane_probe_n_amplitudes', len(pr['A_grid']), 'calibration_membrane_probe.json')
    units = [u for u in pr['probe'][keys[0]] if u != 'FULL']
    put('membrane_probe_reduced_units', ' '.join(units), 'calibration_membrane_probe.json')
    add('MemProbeNfreq', str(len(keys))); add('MemProbeNamp', str(len(pr['A_grid'])))
    add('MemProbeNred', str(len(units)))
    for k, z in zip(keys, ('A', 'B', 'C')):          # keys of the form Om_185w1: 1.85 times omega_1
        code, mode = k.split('_')[1].split('w')
        add(f'MemProbeFreq{z}', f'{int(code) / 100:.2f}\\,\\hat\\omega_{{{int(mode)}}}')
        put(f'membrane_probe_frequency_{z}', f'{int(code) / 100:.2f} w{int(mode)}', 'calibration_membrane_probe.json')

    # ---- 7. Residual of g outside M10S2 and MT12 (values typed by hand before; finding C1-10) ----
    g = np.zeros(40); g[28] = 1.0
    def resid(Q):
        Q = np.linalg.qr(np.asarray(Q, float))[0]
        return float(np.linalg.norm(g - Q @ (Q.T @ g)))
    L = np.load(PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz')
    B2 = np.load(AP / 'apriori_bases2.npz')
    r_md = resid(L['MD12'])
    am = json.load(open(ROOT / 'arc_macros.json' if (ROOT / 'arc_macros.json').exists() else ROOT / 'code/arc_macros.json'))
    assert f'{r_md:.2f}' == am['MDresG'], (r_md, am['MDresG'])      # same rule as export_arc_U12.py
    for name, Q in (('MTenSTwo', B2['MC12']), ('MTTwelve', L['MT12'])):
        r = resid(Q)
        put(f'res_g_{name}', round(r, 4), 'ladder_bases.npz / apriori_bases2.npz')
        add(f'ResG{name}', f'{r:.2f}')

    (ROOT / 'part1_macros.tex').write_text('\n'.join(macros) + '\n')
    with open(ROOT / 'part1_counts.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['quantity', 'value', 'source']); w.writerows(rows_out)
    with open(ROOT / 'part1_amplitudes.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['structure', 'case', 'basis', 'spurious_records', 'spurious_amplitudes', 'amplitudes'])
        w.writerows(amp_rows)
    with open(ROOT / 'part1_lostp1.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['basis', 'A', 'full_stable_P1', 'reduced_covered', 'reduced_stable_P1', 'category'])
        w.writerows(lost_rows)
    print('Wrote part1_macros.tex, part1_counts.csv, part1_amplitudes.csv, part1_lostp1.csv, tables/partb_stability.tex')


if __name__ == '__main__':
    main()
