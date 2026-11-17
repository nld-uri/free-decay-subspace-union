"""Generate events_macros.tex and tables/events.tex for the P = 12 manuscript from the completed
continuation and event audit (read only; no integration). Audit and restart statistics follow the
definitions used by the study's export and check_restart_orientation code, restricted to the four
P = 12 reduced models."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import json, pickle, glob
from pathlib import Path
import numpy as np

ROOT = PT.out('manuscript'); PT.out('manuscript', 'tables'); PT.out('manuscript', 'figures')
BUN = PT.PB / 'bundle_svd_check_2026-11-12'
SH = BUN / 'shadow_study'
UNITS = {'U': 'U12a', 'MT': 'MT12', 'MD': 'MD12', 'POD': 'POD12'}
ev = json.load(open(BUN / 'events12_scores.json'))
E = ev['units']
M = {}
def mac(k, v):
    assert k.isalpha(), k
    M[k] = v
def sci(x, d=2):
    m, e = f"{x:.{d-1}e}".split('e')
    return rf"\ensuremath{{{m}\times10^{{{int(e)}}}}}"

# ---- FULL denominators (identical for all units) ----
for key, name in [('raw_full', 'EvFullRaw'), ('refined_full', 'EvFullRefined'), ('refined_common', 'EvSharedFull'), ('raw_common', 'EvSharedFullRaw')]:
    vals = {E[u][key]['n_events_full'] for u in UNITS.values()}; assert len(vals) == 1; mac(name, str(vals.pop()))
import math
_cm = ev['common_main_range'][1]; mac('EvSharedAmax', f"{math.floor(_cm * 100) / 100:.2f}")   # shared range 0.1 <= A < end of the full main trace
assert float(M['EvSharedAmax']) <= _cm and _cm - float(M['EvSharedAmax']) < 0.01
for k, u in UNITS.items():
    mac('EvMatch' + k, str(E[u]['refined_full']['matched'])); mac('EvUnmatched' + k, str(E[u]['refined_full']['unmatched']))
    mac('EvShared' + k, str(E[u]['refined_common']['matched'])); mac('EvSharedUnmatched' + k, str(E[u]['refined_common']['unmatched']))
    mac('EvRawMatch' + k, str(E[u]['raw_full']['matched'])); mac('EvRawUnmatched' + k, str(E[u]['raw_full']['unmatched']))
    mac('AuditBrackets' + k, str(E[u]['audit']['brackets'])); mac('AuditFailed' + k, str(E[u]['audit']['failed']))
# coverage: every unit spans the census range without gaps
gapfree = all(not E[u]['gaps'] for u in UNITS.values())
assert gapfree
mac('NgapFree', str(sum(1 for u in UNITS.values() if not E[u]['gaps'])))

# ---- full-model reference audit ----
fa = json.load(open(SH / 'results/event_audit/FULL/summary.json')); ff = [r for r in fa if r['status'] != 'audited']
mac('AuditBracketsFull', str(len(fa))); mac('AuditFailedFull', str(len(ff)))
assert len(ff) == 1; mac('AuditFailFullA', f"{min(e['A'] for e in ff[0]['original_events']):.1f}")
# ---- event audit statistics (definitions of the study's export code) ----
audits = []
for u in UNITS.values():
    rows = json.load(open(SH / 'results/event_audit' / u / 'summary.json'))
    assert len(rows) == E[u]['audit']['brackets'], u
    audits += rows
failed = sum(r['status'] != 'audited' for r in audits)
checks = [v for r in audits for v in r.get('crossing_checks', [])]
unres = sum(v['status'] == 'unresolved' for v in checks)
cross = sum(v['status'] == 'unit_crossing_bracketed' for v in checks)
mac('AuditCount', str(len(audits))); mac('FailedCorrections', str(failed)); mac('UnresolvedCrossings', str(unres))
mac('CrossingCount', str(cross)); mac('RearrangementCount', str(len(checks) - unres - cross))
mac('MaxAuditResidual', sci(max(r['max_periodic_residual'] for r in audits if r['status'] == 'audited'), 2))
mac('MaxEventShift', sci(max(v['change_logA'] for r in audits for v in r.get('refinement_comparison', []) if v['change_logA'] is not None), 2))
for k, u in UNITS.items():
    rr = json.load(open(SH / 'results/event_audit' / u / 'summary.json'))
    mac('Unresolved' + k, str(sum(v['status'] == 'unresolved' for r in rr for v in r.get('crossing_checks', []))))
assert failed == sum(E[u]['audit']['failed'] for u in UNITS.values())

# ---- restart orientation (check_restart_orientation.py, applied to saved segments) ----
rows = []
for u in UNITS.values():
    for folder in sorted((SH / 'results/continuation' / u).glob('*')):
        if not folder.is_dir(): continue
        bs = [pickle.load(open(p, 'rb')) for p in sorted(folder.glob('segment_*.pkl'))]
        for a, b in zip(bs[:-1], bs[1:]):
            if len(b['A']) < 2: continue
            delta = np.r_[(b['z0'][1] - a['z0'][-1]) / a['zscale'], b['p'][1] - a['p'][-1]]; t = a['tangent_scaled']
            rows.append((float(delta @ t / np.linalg.norm(delta) / np.linalg.norm(t)),
                         float(np.linalg.norm(b['z0'][0] - a['z0'][-1]) / max(1., np.linalg.norm(a['z0'][-1])))))
mac('RestartCount', str(len(rows))); mac('MinimumRestartCosine', f"{min(c for c, _ in rows):.4f}")
jm = max(j for _, j in rows); mac('MaxRestartJump', '0' if jm == 0 else sci(jm, 2))

# ---- MD12 closed loop of period-one solutions ----
d = pickle.load(open(SH / 'results/continuation/MD12/continuation.pkl', 'rb'))
b = [x for x in d['branches'] if x['start']['which'] == 'seed43_down'][0]
A = b['A']; s = np.sign(np.diff(A)); idx = np.where(s[1:] * s[:-1] < 0)[0] + 1; tp = A[idx]
per = 4; i0 = int(np.where(tp < 200)[0][1])            # second visit to the lowest fold starts the steady cycle
cyc = tp[i0:i0 + per]; assert np.allclose(tp[i0:i0 + 5 * per], np.tile(cyc, 5), rtol=2e-3)
mac('MDloopSeed', f"{b['start']['A']:.2f}"); mac('MDloopSegments', str(b['segment_count']))
assert b['termination'] == 'segment_limit'
lo = A[idx[np.where(tp < 200)[0][0]]:]
mac('MDloopAmin', f"{cyc.min():.1f}"); mac('MDloopAmax', f"{cyc.max():.1f}")   # turning points of the repeated loop
assert abs(cyc.max() - lo.max()) < 0.05 and lo.min() < cyc.min()   # the approach dips below the loop once
mac('MDloopTurns', ', '.join(f"{x:.1f}" for x in cyc)); mac('MDloopCycles', str((len(tp) - i0) // per))
fails = [(r['branch'], [e['A'] for e in r['original_events']]) for r in json.load(open(SH / 'results/event_audit/MD12/summary.json')) if r['status'] != 'audited']
assert len(fails) == 2
loopbi = [i for i, x in enumerate(d['branches']) if x['start']['which'] == 'seed43_down'][0]
md_rows = json.load(open(SH / 'results/event_audit/MD12/summary.json'))
mac('MDloopBrackets', str(sum(r['branch'] == loopbi for r in md_rows)))
mac('MDloopUnresolved', str(sum(v['status'] == 'unresolved' for r in md_rows if r['branch'] == loopbi for v in r.get('crossing_checks', []))))
names = [d['branches'][bi]['start']['which'] for bi, _ in fails]
mac('MDfailA', f"{min(fails[0][1]):.1f}" if names[0] == 'seed43_down' else f"{min(fails[1][1]):.1f}")
mac('MDfailB', f"{min(fails[1][1]):.1f}" if names[0] == 'seed43_down' else f"{min(fails[0][1]):.1f}")
# full-model traces: none stops at the segment limit (no closed loop)
F = pickle.load(open(SH / 'results/continuation/FULL/continuation.pkl', 'rb'))
assert not any(x['termination'] == 'segment_limit' for x in F['branches'])

# ---- table ----
rows = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
        "& \\multicolumn{2}{c}{Whole range} & \\multicolumn{2}{c}{Shared range} & \\multicolumn{2}{c}{Local audit}\\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
        "Model & Matched & Unmatched & Matched & Unmatched & Brackets & Failed\\\\\\midrule"]
for k, u in UNITS.items():
    rows.append(f"{u} & {E[u]['refined_full']['matched']} & {E[u]['refined_full']['unmatched']} & {E[u]['refined_common']['matched']} & {E[u]['refined_common']['unmatched']} & {E[u]['audit']['brackets']} & {E[u]['audit']['failed']}\\\\")
# SOD12 (comparator workspace): whole range only, because its main trace stopped at the segment limit
SE = json.load(open(PT.PB / 'sod_comparator_2026-11-15' / 'events12_scores.json'))['units']
for key in ('raw_full', 'refined_full'):
    assert all(SE[u][key]['n_events_full'] == E['U12a'][key]['n_events_full'] for u in SE)
assert SE['U12a']['refined_full'] == E['U12a']['refined_full'] and SE['U12a']['raw_full'] == E['U12a']['raw_full'] and SE['U12a']['audit'] == E['U12a']['audit']
mac('ReproMatchU', str(SE['U12a']['refined_full']['matched'])); mac('ReproUnmatchedU', str(SE['U12a']['refined_full']['unmatched']))
mac('ReproBracketsU', str(SE['U12a']['audit']['brackets'])); mac('ReproFailedU', str(SE['U12a']['audit']['failed']))
sd = SE['SOD12']; assert len(sd['gaps']) == 1
mac('EvMatchSOD', str(sd['refined_full']['matched'])); mac('EvUnmatchedSOD', str(sd['refined_full']['unmatched']))
mac('AuditBracketsSOD', str(sd['audit']['brackets'])); mac('AuditFailedSOD', str(sd['audit']['failed']))
mac('SODgapLo', f"{sd['gaps'][0][0]:.1f}"); mac('SODgapHi', f"{sd['gaps'][0][1]:.1f}")
mt = [t for t in sd['traces'] if t[0] == 'main'][0]; assert mt[3] == 'segment_limit'; mac('SODsegA', f"{mt[2]:.1f}")
assert abs(mt[2] - sd['gaps'][0][0]) < 0.1
assert all(not SE[u]['gaps'] for u in ('U12a', 'MDu84', 'MDu40'))
AE = json.load(open(PT.PB / 'apriori_comparator_2026-11-16' / 'apriori_event_scores.json'))['units']
for fk, nm in (('KRY12b', 'M9F3'), ('KRY12a', 'M10F2'), ('LP12', 'FP12'), ('CB12', 'CB12'), ('MC12', 'M10S2')):
    e = AE[fk]; assert not e['gaps']
    rows.append(f"{nm} & {e['refined_full']['matched']} & {e['refined_full']['unmatched']} & {e['refined_common']['matched']} & {e['refined_common']['unmatched']} & {e['audit']['brackets']} & {e['audit']['failed']}\\\\")
rows.append(f"SOD12 & {sd['refined_full']['matched']} & {sd['refined_full']['unmatched']} & -- & -- & {sd['audit']['brackets']} & {sd['audit']['failed']}\\\\")
# row order of the other tables: explicit shapes, decay-record union, then the standard bases
_ORD = ['M9F3', 'M10F2', 'FP12', 'U12a', 'MD12', 'M10S2', 'CB12', 'POD12', 'SOD12', 'MT12']
_head = [r for r in rows if r.split(' & ')[0] not in _ORD]; _body = {r.split(' & ')[0]: r for r in rows if r.split(' & ')[0] in _ORD}
assert sorted(_body) == sorted(_ORD) and len(_head) + len(_body) == len(rows)
rows = _head + [_body[k] for k in _ORD]
rows += ["\\bottomrule", "\\end{tabular}"]
(ROOT / 'tables' / 'events.tex').write_text('\n'.join(rows) + '\n')
lines = ["% Generated by code/export_events_U12.py from events12_scores.json and the shadow-study continuation/audit results; do not edit by hand."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
(ROOT / 'events_macros.tex').write_text('\n'.join(lines) + '\n')
json.dump(M, open(ROOT / 'events_macros.json', 'w'), indent=1)
print(len(M), 'event macros'); print({k: M[k] for k in ['AuditCount', 'FailedCorrections', 'UnresolvedCrossings', 'CrossingCount', 'RearrangementCount', 'MaxAuditResidual', 'MaxEventShift', 'RestartCount', 'MinimumRestartCosine', 'MaxRestartJump', 'MDloopAmin', 'MDloopAmax', 'MDloopTurns', 'MDloopCycles', 'MDfailA', 'MDfailB']})
