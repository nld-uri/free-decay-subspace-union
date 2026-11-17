"""Reproduction checks from stored records (minutes; no census or continuation integration).

 1. build_ladder.py rebuilds every ladder basis; projector differences to data/ladder_bases.npz < 1e-12.
 2. score_census12.py rescoring of the stored census reproduces tau of U12a, MD12, POD12, MT12 and
    data/census12_scores.json.
 3. Census agreement tau and spurious aperiodic counts of M9F3, M10F2, FP12, U12a, MD12, M10S2 and CB12 at the
    three forcing frequencies, scored here from the stored census and transfer records with the engine's rules,
    against the macros written by src/manuscript/export_arc_U12.py from the stored score files.
 4. Event-candidate matching of M9F3, FP12, CB12 and M10S2 (refined, whole range), recomputed from the stored
    continuations and audits, and the fraction of the amplitude grid on which each of these reduced models agrees
    with the full model on the existence of a stable period-one response.
 5. Leverage of the spring mass for U12a, MD12, MT12, POD12, SOD12, FP12 and CB12, from the stored bases.
 6. The Kumar-Burton identity and the family-member identity (src/manuscript/check_kb_identity.py,
    check_family_members.py).
Outputs go to a temporary OUTPUT_ROOT; stored data are only read. Usage:  python tools/check_reproduction.py
"""
import json, os, pickle, re, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import paths as PT

def gate():
    while os.getloadavg()[0] >= 12:      # launch gate used throughout the study
        time.sleep(20)

def run(script, out, env_extra=None, args=()):
    gate()
    env = dict(os.environ, OUTPUT_ROOT=str(out), DATA_ROOT=str(PT.DATA)); env.update(env_extra or {})
    t = time.time(); r = subprocess.run([sys.executable, str(script), *args], env=env, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-2000:], r.stderr[-3000:]); raise SystemExit(f'{script} failed')
    return time.time() - t, r.stdout

def macros(path):
    return dict(re.findall(r'\\newcommand\{\\(\w+)\}\{(.*)\}', Path(path).read_text()))

failed = []
def check(name, ok, msg):
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {msg}")
    if not ok: failed.append(name)

EVENTS = r"""
import json, sys, numpy as np
sys.path.insert(0, sys.argv[1]); import paths as PT; sys.path.insert(0, str(PT.ENGINE_CODE))
import engine as e, analyze_results as AR
units = sys.argv[2].split(',')
cen = {u: AR.census(u) for u in ['FULL'] + units}; rb = {u: AR.refined_branchlist(u) for u in cen}
ref = AR.reference(cen['FULL'], rb['FULL']); res = {}
for u in units:
    s = AR.score(cen[u], ref, rb[u], min(e.GRID), max(e.GRID))
    res[u] = dict(matched=s['n_events_matched'], unmatched=s['n_unmatched'], n_full=s['n_events_full'])
print(json.dumps(res))
"""

with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / 'out'
    # 1-2: ladder bases and the P = 12 census scores
    s, _ = run(PT.SRC / 'identification/build_ladder.py', out)
    A = np.load(out / 'ladder_bases.npz'); B = np.load(PT.DATA / 'ladder_bases.npz')
    worst = max(np.abs(A[k] @ A[k].T - B[k] @ B[k].T).max() for k in B.files)
    check('ladder bases', sorted(A.files) == sorted(B.files) and worst < 1e-12, f'{len(B.files)} bases, max projector difference {worst:.1e}')
    s, _ = run(PT.SRC / 'scoring/score_census12.py', out)
    new = json.load(open(out / 'census12_scores.json')); old = json.load(open(PT.DATA / 'census12_scores.json'))
    for u in ('U12a', 'MD12', 'POD12', 'MT12'):
        check('census12 ' + u, abs(new['scores'][u]['tau'] - old['scores'][u]['tau']) < 1e-12, f"tau {new['scores'][u]['tau']:.4f}")

    # generated macros of the force-direction argument (from the stored score files)
    run(PT.SRC / 'manuscript/export_arc_U12.py', out)
    M = macros(out / 'manuscript/arc_macros.tex')

    # 3: tau and spurious counts from the records, with the engine's scoring rules
    sys.path.insert(0, str(PT.ENGINE_CODE)); import engine as E, analyze_results as AR, score_numeric as sc
    full, _ = E.model('FULL')
    def recs(d): return [pickle.load(open(p, 'rb'))['record'] for p in sorted(Path(d).glob('*.pkl'))]
    def score(F, red):
        ref = AR.reference({'records': F, 'spec': {'grid': E.GRID}}, []); red = {(r['j'], r['ic']): r for r in red}
        rows = [(rf, red[(rf['j'], rf['ic'])], sc.record_score('S5', ref, rf, red[(rf['j'], rf['ic'])])[0]) for rf in F]
        S = [x for _, _, x in rows if x is not None]
        spur = sum(1 for rf, rr, _ in rows if rf['A'] >= 50 and rf['type'].startswith('P') and rf['type'][1:].isdigit() and rr['type'] in ('CH', 'QP', 'UND'))
        return float(np.mean(S)), spur
    KEY = {'M9F3': ('Shthree', 'KRY12b'), 'M10F2': ('Shtwo', 'KRY12a'), 'FP12': ('FP', 'LP12'), 'U12a': ('U', 'U12a'),
           'MD12': ('MD', 'MD12'), 'M10S2': ('Stwo', 'MC12'), 'CB12': ('CB', 'CB12')}
    def unit_dir(stored, tag):
        if tag == 'orig':
            return PT.APRIORI / 'census' / stored if stored not in ('U12a', 'MD12') else PT.CENSUS / stored
        return (PT.APRIORI if stored not in ('U12a', 'MD12') else PT.SOD) / 'transfer' / tag / stored
    for tag, z in (('orig', ''), ('w3', 'Three'), ('w2', 'Two')):
        F = recs(PT.CENSUS / 'FULL') if tag == 'orig' else recs(PT.SOD / 'transfer' / tag / 'FULL')
        for name, (k, stored) in KEY.items():
            R = recs(unit_dir(stored, tag)); tau, spur = score(F, R)
            ok = f'{tau:.3f}' == M['ArcTau' + k + z] and str(spur) == M['ArcSp' + k + z]
            check(f'census {name} {tag}', ok, f'tau {tau:.3f} (macro {M["ArcTau" + k + z]}), spurious {spur} (macro {M["ArcSp" + k + z]})')

    # 4: event matching of M9F3, FP12, CB12, M10S2 in a temporary study tree built from the stored records
    tree = Path(tmp) / 'events_tree'; (tree / 'results/census').mkdir(parents=True)
    sh = PT.APRIORI / 'shadow_apriori'
    for f in sh.iterdir():
        if f.is_file(): os.symlink(f, tree / f.name)
    for f in (sh / 'results').iterdir():
        if f.is_file(): os.symlink(f, tree / 'results' / f.name)
    for d in ('continuation', 'event_audit'): os.symlink(sh / 'results' / d, tree / 'results' / d)
    EVU = {'M9F3': ('KRY12b', 'Fthree'), 'FP12': ('LP12', 'FP'), 'CB12': ('CB12', 'CB'), 'M10S2': ('MC12', 'Stwo')}
    os.symlink(PT.CENSUS / 'FULL', tree / 'results/census/FULL')
    for stored, _ in EVU.values(): os.symlink(PT.APRIORI / 'census' / stored, tree / 'results/census' / stored)
    ev = Path(tmp) / 'events.py'; ev.write_text(EVENTS)
    _, txt = run(ev, out, {'STUDY_ROOT': str(tree)}, args=(str(PT.SRC), ','.join(s_ for s_, _ in EVU.values())))
    res = json.loads(txt.strip().splitlines()[-1])
    for name, (stored, k) in EVU.items():
        r = res[stored]
        check('events ' + name, str(r['matched']) == M['EvMatch' + k] and str(r['unmatched']) == M['EvUnmatched' + k],
              f"{r['matched']} of {r['n_full']} matched, {r['unmatched']} unmatched (macros {M['EvMatch' + k]}, {M['EvUnmatched' + k]})")
    # stable period-one existence on the amplitude grid of the stability comparison
    STC = json.load(open(PT.SOD / 'stability_compare.json')); lo, hi, ng = STC['grid']; grid = np.geomspace(lo, hi, int(ng))
    def stable_on_grid(brs):
        st = np.zeros(len(grid), bool)
        for b in brs:
            A_ = np.asarray(b['A'], float); s_ = np.asarray(b['stable'], bool)
            for i in range(len(A_) - 1):
                if s_[i] and s_[i + 1]: st |= (grid >= min(A_[i], A_[i + 1])) & (grid <= max(A_[i], A_[i + 1]))
        return st
    CP = sh / 'results/continuation'; stF = stable_on_grid(pickle.load(open(CP / 'FULL/continuation.pkl', 'rb'))['branches'])
    for name, (stored, k) in EVU.items():
        st = stable_on_grid(pickle.load(open(CP / stored / 'continuation.pkl', 'rb'))['branches'])
        agree = float((st == stF).mean())
        check('stable P1 ' + name, f'{agree:.3f}' == M['StabAgree' + k], f'agreement {agree:.3f} on {len(grid)} amplitudes (macro {M["StabAgree" + k]})')

    # 5: leverage of mass 29
    L = np.load(PT.DATA / 'ladder_bases.npz'); SB = np.load(PT.SOD / 'sod_bases.npz'); B3 = np.load(PT.APRIORI / 'apriori_bases3.npz')
    for t, Q in (('U', L['U12a']), ('MD', L['MD12']), ('MT', L['MT12']), ('POD', L['POD12']), ('SOD', SB['SOD12']), ('FP', B3['LP12']), ('CB', B3['CB12'])):
        lev = float((np.linalg.qr(Q)[0][28] ** 2).sum())
        check('leverage ' + t, f'{lev:.3f}' == M['Lev' + t], f'{lev:.3f} (macro {M["Lev" + t]})')

    # 6: identities
    for s_ in ('check_kb_identity.py', 'check_family_members.py'):
        _, txt = run(PT.SRC / 'manuscript' / s_, out)
        check(s_, True, txt.strip().splitlines()[-1])

print('ALL CHECKS PASSED' if not failed else f'FAILED: {failed}')
sys.exit(1 if failed else 0)
