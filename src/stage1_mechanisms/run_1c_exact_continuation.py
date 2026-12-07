"""Stage 1, Experiment 1C (Revised): Exact Pseudo-Arclength Continuation & Physical Floquet Audit.
Part A: Evaluates ALREADY-STORED exact multi-branch DOP853 continuations at w_main (2.05 w1) for FULL
        and 12 P=12 bases (comparing strictly at the physical stability boundary |mu| = 1).
Part B: Runs gc.continue_branch pseudo-arclength continuation (plus census-P1 seeding where needed)
        at w_main (Um40, SHB12, BR12_fo, BR12_so), w2 (1.03 w2), and w3 (1.03 w3).
Zero HB7 and zero coarse RK4.
"""
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMBA_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[0]))
import paths as PT
H = PT.out('stage1_mechanisms')
PB = PT.PB
AP = PT.APRIORI
ST = PT.STUDY
SD = PT.SOD

sys.path.insert(0, str(PT.ENGINE_CODE))
sys.path.insert(0, str(PT.ENGINE_VENDOR))
import engine as E  # noqa: E402
gc = E.gc
PR = json.load(open(SD / 'transfer_protocol.json'))


def load_ground_truth():
    fr = json.load(open(AP / 'force_representation.json'))
    ts = json.load(open(AP / 'apriori_transfer_scores.json'))
    gt = {'w_main': {}, 'w3': {}, 'w2': {}}
    for row in fr['rows']:
        gt['w_main'][row['unit']] = {'spur': int(row['spurious']), 'tau': float(row['tau']), 'tau_A50': float(row['tau_A50'])}
    for tag in ('w3', 'w2'):
        for unit, info in ts[tag].items():
            gt[tag][unit] = {'spur': int(info['spur']), 'tau': float(info['tau']), 'tau_A50': float(info['tau_hi'])}
    return gt


def load_bases():
    bases = {}
    sources = [
        PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz',
        PB / 'sod_comparator_2026-11-15/sod_bases.npz',
        PB / 'sod_comparator_2026-11-15/hybrid_bases.npz',
        AP / 'apriori_bases.npz',
        AP / 'apriori_bases2.npz',
        AP / 'apriori_bases3.npz',
        H / 'br12_bases.npz',
    ]
    for src in sources:
        if not src.exists():
            continue
        z = np.load(src)
        for k in z.files:
            if k not in bases:
                Q = np.asarray(z[k], float)
                if Q.shape == (40, 12):
                    if np.linalg.norm(Q.T @ Q - np.eye(12)) > 1e-12:
                        Q, _ = np.linalg.qr(Q)
                    bases[k] = Q
    return bases


def eval_branches_at_A(branches, A_vals):
    """For each A_target in A_vals, inspect all linearly interpolated crossings across all branch segments.
    Returns per-A: has_any (bool), has_stable (bool), min_max_mu (float or None), peak_max_mu (float or None),
    instab_kinds (list of kinds on crossings).
    """
    A_vals = np.asarray(A_vals, float)
    out = []
    for At in A_vals:
        cross_mus = []
        cross_stab = []
        cross_kinds = []
        for b in branches:
            A = np.asarray(b['A'], float)
            mu = np.asarray(b['mult'])
            if len(A) < 2:
                continue
            max_m = np.max(np.abs(mu), axis=1)
            lo = np.minimum(A[:-1], A[1:])
            hi = np.maximum(A[:-1], A[1:])
            hits = np.where((lo <= At) & (At <= hi))[0]
            for i in hits:
                denom = A[i + 1] - A[i]
                t = 0.0 if abs(denom) < 1e-14 else (At - A[i]) / denom
                # Linearly interpolate Floquet max modulus & check endpoint stability
                m_interp = (1.0 - t) * max_m[i] + t * max_m[i + 1]
                # Use both endpoints & interpolation conservatively to identify unstable vs stable sheet
                is_st = bool(b['stable'][i] and b['stable'][i + 1]) if (t > 0.05 and t < 0.95) else bool(b['stable'][i if t <= 0.5 else i + 1])
                cross_mus.append(float(m_interp))
                cross_stab.append(is_st)
                if not is_st:
                    idx = i if m_interp == max_m[i] or t <= 0.5 else i + 1
                    op, om, oc = gc.classify_multipliers(mu[idx])
                    knds = []
                    if op > 0:
                        knds.append('fold')
                    if om > 0:
                        knds.append('PD')
                    if oc > 0:
                        knds.append('NS')
                    cross_kinds.append('+'.join(knds) if knds else 'unst')
        if not cross_mus:
            out.append(dict(A=float(At), covered=False, stable=None, min_max_mu=None, peak_max_mu=None, kinds=[]))
        else:
            out.append(dict(
                A=float(At),
                covered=True,
                stable=bool(any(cross_stab)),
                min_max_mu=float(min(cross_mus)),
                peak_max_mu=float(max(cross_mus)),
                kinds=sorted(set(cross_kinds)),
            ))
    return out


def summarize_against_full(rows, full_rows):
    paired = [(r, f) for r, f in zip(rows, full_rows) if r['covered'] and f['covered']]
    f_stab = [f for r, f in paired if f['stable']]
    spur_unst = [r for r, f in paired if f['stable'] and not r['stable']]
    agree = sum(1 for r, f in paired if r['stable'] == f['stable'])
    cov = sum(1 for r in rows if r['covered'])
    n_stab = sum(1 for r in rows if r['covered'] and r['stable'])
    min_mus = [r['min_max_mu'] for r in rows if r['covered'] and r['min_max_mu'] is not None]
    peak_mus = [r['peak_max_mu'] for r in rows if r['covered'] and r['peak_max_mu'] is not None]
    kinds_sp = sorted({k for r, f in paired if (f['stable'] and not r['stable']) for k in r['kinds']})
    return {
        'n_points': len(rows),
        'n_covered': cov,
        'frac_stable': n_stab / cov if cov else None,
        'n_full_stable': len(f_stab),
        'n_spurious_unst': len(spur_unst),
        'frac_spurious_unst': len(spur_unst) / len(f_stab) if f_stab else None,
        'stab_agree': agree / len(paired) if paired else None,
        'worst_best_branch_mu': max(min_mus) if min_mus else None,
        'peak_branch_mu': max(peak_mus) if peak_mus else None,
        'spurious_instab_kinds': kinds_sp,
    }


def run_part_a():
    stored_paths = {
        'FULL': PB / 'bundle_svd_check_2026-11-12/shadow_study/results/continuation/FULL/continuation.pkl',
        'U12a': PB / 'bundle_svd_check_2026-11-12/shadow_study/results/continuation/U12a/continuation.pkl',
        'MD12': PB / 'bundle_svd_check_2026-11-12/shadow_study/results/continuation/MD12/continuation.pkl',
        'MT12': PB / 'bundle_svd_check_2026-11-12/shadow_study/results/continuation/MT12/continuation.pkl',
        'POD12': PB / 'bundle_svd_check_2026-11-12/shadow_study/results/continuation/POD12/continuation.pkl',
        'MDu84': PB / 'sod_comparator_2026-11-15/shadow_swaps/results/continuation/MDu84/continuation.pkl',
        'MDu40': PB / 'sod_comparator_2026-11-15/shadow_swaps/results/continuation/MDu40/continuation.pkl',
        'SOD12': PB / 'sod_comparator_2026-11-15/shadow_swaps/results/continuation/SOD12/continuation.pkl',
        'KRY12b': PB / 'apriori_comparator_2026-11-16/shadow_apriori/results/continuation/KRY12b/continuation.pkl',
        'KRY12a': PB / 'apriori_comparator_2026-11-16/shadow_apriori/results/continuation/KRY12a/continuation.pkl',
        'LP12': PB / 'apriori_comparator_2026-11-16/shadow_apriori/results/continuation/LP12/continuation.pkl',
        'CB12': PB / 'apriori_comparator_2026-11-16/shadow_apriori/results/continuation/CB12/continuation.pkl',
        'MC12': PB / 'apriori_comparator_2026-11-16/shadow_apriori/results/continuation/MC12/continuation.pkl',
    }
    A_grid19 = np.asarray(E.GRID[32:], float)
    A_dense = np.geomspace(50.0, 1747.8, 200)
    gt = load_ground_truth()['w_main']

    loaded = {u: pickle.load(open(p, 'rb'))['branches'] for u, p in stored_paths.items()}
    full_19 = eval_branches_at_A(loaded['FULL'], A_grid19)
    full_200 = eval_branches_at_A(loaded['FULL'], A_dense)

    res_a = {'FULL_grid19': full_19, 'units': {}}
    for u, branches in loaded.items():
        r19 = eval_branches_at_A(branches, A_grid19)
        r200 = eval_branches_at_A(branches, A_dense)
        s19 = summarize_against_full(r19, full_19)
        s200 = summarize_against_full(r200, full_200)
        res_a['units'][u] = {
            'n_branches': len(branches),
            'spur': gt.get(u, {}).get('spur'),
            'tau': gt.get(u, {}).get('tau'),
            'grid19': s19,
            'dense200': s200,
        }
    return res_a, loaded


def _census_seed_dir(tag, unit):
    if unit in ('BR12_fo', 'BR12_so'):
        return H / 'census_1a' / tag / unit
    if tag == 'w_main':
        if unit in ('U12a', 'MD12', 'MT12', 'POD12'):
            return PB / 'bundle_svd_check_2026-11-12/census12' / unit
        if unit in ('Um40', 'MDu84', 'SOD12'):
            return PB / 'sod_comparator_2026-11-15/census' / unit
        return AP / 'census' / unit
    else:
        if unit == 'FULL':
            return SD / 'transfer' / tag / 'FULL'
        if unit in ('U12a', 'MD12', 'MT12', 'POD12', 'SOD12'):
            return SD / 'transfer' / tag / unit
        return AP / 'transfer' / tag / unit


def trace_segmented(sysm, z_start, A_start, om, direction, A_end, max_segments=15, pts_per_seg=80, p_min=0.07, p_max=1800.0):
    z = np.asarray(z_start, float).copy()
    A = float(A_start)
    phys_tan = None
    ds = 0.02
    segs = []
    goal = np.log(A_end)
    for _ in range(max_segments):
        sx = max(1.0, float(np.max(abs(z[:sysm.n]))))
        sv = max(om, float(np.max(abs(z[sysm.n:]))))
        scale = np.r_[np.full(sysm.n, sx), np.full(sysm.n, sv)]
        initial = None if phys_tan is None else np.r_[phys_tan[:-1] / scale, phys_tan[-1]]
        b = gc.continue_branch(
            sysm, z, A, om, pname='logA', p_end=goal, k=1,
            ds=ds, ds_min=1e-6, ds_max=0.10, dp_max=0.04, max_pts=pts_per_seg,
            tol=1e-10, rtol=1e-10, atol=1e-12, direction=direction, zscale=scale,
            initial_tangent=initial, p_bounds=(np.log(p_min), np.log(p_max)), wall=18,
        )
        segs.append(b)
        if len(b['A']) < 2:
            break
        z = b['z0'][-1].copy()
        A = float(b['A'][-1])
        t = b['tangent_scaled']
        phys_tan = np.r_[t[:-1] * b['zscale'], t[-1]]
        ds = min(0.10, max(0.02, float(b.get('ds_final', 0.02))))
        if (direction > 0 and A >= A_end * 0.995) or (direction < 0 and A <= A_end * 1.005):
            break
        if len(b['A']) < pts_per_seg and float(b.get('wall', 0)) < 17.0:
            break
    segs = [s for s in segs if len(s['A']) > 0]
    if not segs:
        return dict(A=np.array([]), mult=np.empty((0, 2 * sysm.n)), stable=np.array([], bool))
    keys = ['p', 'A', 'Om', 'z0', 'mult', 'stable']
    out = {k: np.concatenate([s[k] if i == 0 else s[k][1:] for i, s in enumerate(segs)], axis=0) for k in keys}
    return out


def _extract_full_grid_states(branches, grid_hi):
    """For each A in grid_hi (j=32..50), extract best P1 state z0 (80,) preferring stable branch."""
    out = {}
    for idx_j, At in enumerate(grid_hi):
        j = 32 + idx_j
        cands = []
        for b in branches:
            A = np.asarray(b['A'], float)
            if len(A) < 2:
                continue
            lo = np.minimum(A[:-1], A[1:])
            hi = np.maximum(A[:-1], A[1:])
            hits = np.where((lo <= At) & (At <= hi))[0]
            for i in hits:
                denom = A[i + 1] - A[i]
                t = 0.0 if abs(denom) < 1e-14 else (At - A[i]) / denom
                z_i = (1.0 - t) * np.asarray(b['z0'][i], float) + t * np.asarray(b['z0'][i + 1], float)
                st = bool(b['stable'][i])
                cands.append((0 if st else 1, z_i))
        if cands:
            cands.sort(key=lambda x: x[0])
            out[j] = cands[0][1]
    return out


def _describe_mu(mu):
    abs_m = np.abs(mu)
    op, om, oc = gc.classify_multipliers(mu)
    kinds = []
    if op > 0:
        kinds.append('fold')
    if om > 0:
        kinds.append('PD')
    if oc > 0:
        kinds.append('NS')
    return float(abs_m.max()), sorted(set(kinds))


def _record_at_j(by_j, j, A, sh):
    mx, kinds = _describe_mu(sh['mult'])
    entry = dict(j=j, A=float(A), max_mu=mx, stable=bool(mx <= 1.0), kinds=kinds, res=float(sh['res']), z0=sh['z0'].copy())
    by_j.setdefault(j, []).append(entry)


def _micro_bridge(sysm, z_start, A_start, A_target, om, n_sub=6):
    """Fixed-A homotopy shooting from (z_start, A_start) to A_target; immune to exp(p) overflow."""
    z = np.asarray(z_start, float).copy()
    As = np.geomspace(A_start, A_target, n_sub + 1)[1:]
    sh_last = None
    for Ak in As:
        sh = gc.shoot(sysm, z, float(Ak), om, k=1, tol=1e-9, maxit=15, rtol=1e-10, atol=1e-12, damping=True)
        if not sh['converged']:
            return None
        z = sh['z0']
        sh_last = sh
    return sh_last


def _solve_full_freq(tag, om):
    full, _ = E.model('FULL')
    cdir = SD / 'transfer' / tag / 'FULL'
    by_j = {}
    grid = np.asarray(E.GRID, float)
    for j in range(32, 51):
        A = float(grid[j])
        for ic in ('up', 'down', 'rest', 'rand1', 'rand2'):
            p = cdir / f'{ic}_{j:02d}.pkl'
            if not p.exists():
                continue
            rec = pickle.load(open(p, 'rb'))['record']
            if rec.get('type') != 'P1':
                continue
            zc = rec.get('z_end')
            if zc is None:
                continue
            sh = gc.shoot(full, np.asarray(zc, float), A, om, k=1, tol=1e-9, maxit=15, rtol=1e-10, atol=1e-12)
            if sh['converged']:
                _record_at_j(by_j, j, A, sh)
                break
    # Bridge missing amplitudes sequentially upward and downward from converged neighbors
    for direction in (range(32, 51), range(50, 31, -1)):
        for j in direction:
            if j in by_j:
                continue
            anchors = [k for k in by_j if (k < j if direction.step > 0 else k > j)]
            if not anchors:
                continue
            near = max(anchors) if direction.step > 0 else min(anchors)
            if abs(j - near) > 4:
                continue
            sh_b = _micro_bridge(full, by_j[near][0]['z0'], float(grid[near]), float(grid[j]), om, n_sub=4 * abs(j - near))
            if sh_b is not None:
                _record_at_j(by_j, j, float(grid[j]), sh_b)
    # Assemble unified FULL per-j rows & state dict
    rows = []
    z_full = {}
    for j in range(32, 51):
        A = float(grid[j])
        if j in by_j:
            cands = by_j[j]
            any_st = any(c['stable'] for c in cands)
            z_best = sorted(cands, key=lambda c: (0 if c['stable'] else 1, c['max_mu']))[0]['z0']
            z_full[j] = z_best
            rows.append(dict(
                A=A, covered=True, stable=any_st,
                min_max_mu=min(c['max_mu'] for c in cands),
                peak_max_mu=max(c['max_mu'] for c in cands),
                kinds=sorted({k for c in cands if not c['stable'] for k in c['kinds']}),
            ))
        else:
            rows.append(dict(A=A, covered=False, stable=None, min_max_mu=None, peak_max_mu=None, kinds=[]))
    return rows, z_full


def continue_unit_freq(task):
    tag, om, unit, bases_file, z_full_tag = task
    t0 = time.time()
    full, _ = E.model('FULL')
    Q = np.load(bases_file)[unit]
    sysm = gc.galerkin_rom(full, Q)
    cdir = _census_seed_dir(tag, unit)
    grid = np.asarray(E.GRID, float)
    by_j = {}

    for j in range(32, 51):
        A = float(grid[j])
        # (a) Seed from ALL stored census P1 orbits (keeps coexisting sheets)
        if cdir.exists():
            for ic in ('up', 'down', 'rest', 'rand1', 'rand2'):
                p_rec = cdir / f'{ic}_{j:02d}.pkl'
                if not p_rec.exists():
                    continue
                rec = pickle.load(open(p_rec, 'rb'))['record']
                if rec.get('type') != 'P1':
                    continue
                zc = rec.get('z_end_red')
                if zc is None:
                    continue
                sh = gc.shoot(sysm, np.asarray(zc, float), A, om, k=1, tol=1e-9, maxit=15, rtol=1e-10, atol=1e-12)
                if sh['converged']:
                    _record_at_j(by_j, j, A, sh)
        # (b) Also seed from projected FULL P1 state to locate unstable/other P1 branches
        zf = z_full_tag.get(j)
        if zf is not None:
            zp = np.r_[Q.T @ zf[:40], Q.T @ zf[40:]]
            sh2 = gc.shoot(sysm, zp, A, om, k=1, tol=1e-9, maxit=15, rtol=1e-10, atol=1e-12)
            if sh2['converged']:
                _record_at_j(by_j, j, A, sh2)

    n_direct = len(by_j)
    # (c) Bridge uncovered grid points via fixed-A homotopy micro-stepping (zero exp overflow)
    n_bridged = 0
    for direction in (range(32, 51), range(50, 31, -1)):
        for j in direction:
            if j in by_j:
                continue
            anchors = [k for k in by_j if (k < j if direction.step > 0 else k > j)]
            if not anchors:
                continue
            near = max(anchors) if direction.step > 0 else min(anchors)
            if abs(j - near) > 4:
                continue
            sh_b = _micro_bridge(sysm, by_j[near][0]['z0'], float(grid[near]), float(grid[j]), om, n_sub=4 * abs(j - near))
            if sh_b is not None:
                _record_at_j(by_j, j, float(grid[j]), sh_b)
                n_bridged += 1

    rows = []
    for j in range(32, 51):
        A = float(grid[j])
        if j in by_j:
            cands = by_j[j]
            any_st = any(c['stable'] for c in cands)
            rows.append(dict(
                A=A, covered=True, stable=any_st,
                min_max_mu=min(c['max_mu'] for c in cands),
                peak_max_mu=max(c['max_mu'] for c in cands),
                kinds=sorted({k for c in cands if not c['stable'] for k in c['kinds']}),
            ))
        else:
            rows.append(dict(A=A, covered=False, stable=None, min_max_mu=None, peak_max_mu=None, kinds=[]))

    return tag, unit, rows, n_direct, n_bridged, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part-a', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    res_a, loaded_main = run_part_a()
    print('=== PART A: STORED EXACT CONTINUATION STABILITY AT w_main (2.05 w1, |mu|=1) ===')
    print(f"{'unit':7s} {'spur':>4s} {'tau':>6s} | {'cov19':>5s} {'fStab200':>8s} {'spurUnst19':>10s} {'agree19':>7s} {'agree200':>8s} {'worstBestMu':>11s} {'kinds':>12s}")
    ordered_a = ['FULL', 'KRY12b', 'U12a', 'KRY12a', 'LP12', 'MDu40', 'POD12', 'MDu84', 'MT12', 'MD12', 'SOD12', 'CB12', 'MC12']
    for u in ordered_a:
        d = res_a['units'][u]
        g, d2 = d['grid19'], d['dense200']
        sp_s = '--' if d['spur'] is None else f"{d['spur']:4d}"
        ta_s = '  --  ' if d['tau'] is None else f"{d['tau']:6.3f}"
        print(
            f"{u:7s} {sp_s} {ta_s} | {g['n_covered']:2d}/19 {d2['frac_stable']:8.3f} "
            f"{g['n_spurious_unst']:2d}/{g['n_full_stable']:<2d}      {g['stab_agree']:7.3f} {d2['stab_agree']:8.3f} "
            f"{g['worst_best_branch_mu']:11.3f} {','.join(g['spurious_instab_kinds']) or '-':>12s}"
        )
    if args.part_a:
        json.dump(res_a, open(H / 'results_1c_part_a.json', 'w'), indent=2)
        return

    bases = load_bases()
    bases_file = str(H / 'all_bases_1c.npz')
    np.savez(bases_file, **bases)

    # First compute/extract FULL reference P1 orbits & stability across w_main, w2, w3
    print('\nResolving FULL reference P1 grid states at w2 and w3 via census shooting + local bridging...', flush=True)
    full_refs = {'w_main': res_a['FULL_grid19']}
    z_full_by_tag = {'w_main': _extract_full_grid_states(loaded_main['FULL'], np.asarray(E.GRID[32:], float))}
    for tag in ('w2', 'w3'):
        om = float(PR['frequencies'][tag])
        frows, zmap = _solve_full_freq(tag, om)
        full_refs[tag] = frows
        z_full_by_tag[tag] = zmap
        cov = sum(1 for r in frows if r['covered'])
        st = sum(1 for r in frows if r['covered'] and r['stable'])
        print(f"  [FULL {tag}] cov19={cov}/19 stab19={st}", flush=True)

    part_b_targets = [
        ('w_main', float(E.PLAN['Om']), 'Um40'),
        ('w_main', float(E.PLAN['Om']), 'SHB12'),
        ('w_main', float(E.PLAN['Om']), 'BR12_so'),
        ('w_main', float(E.PLAN['Om']), 'BR12_fo'),
        ('w2', float(PR['frequencies']['w2']), 'POD12'),
        ('w2', float(PR['frequencies']['w2']), 'U12a'),
        ('w2', float(PR['frequencies']['w2']), 'KRY12b'),
        ('w2', float(PR['frequencies']['w2']), 'MD12'),
        ('w2', float(PR['frequencies']['w2']), 'CB12'),
        ('w2', float(PR['frequencies']['w2']), 'MC12'),
        ('w3', float(PR['frequencies']['w3']), 'SHB12'),
        ('w3', float(PR['frequencies']['w3']), 'U12a'),
        ('w3', float(PR['frequencies']['w3']), 'KRY12b'),
        ('w3', float(PR['frequencies']['w3']), 'MD12'),
    ]
    tasks = [(tag, om, u, bases_file, z_full_by_tag[tag]) for tag, om, u in part_b_targets]
    print(f'\nRunning census-seeded + projected-FULL exact shooting on {len(tasks)} targets ({args.workers} workers)...', flush=True)

    gt = load_ground_truth()
    part_b_summary = {
        tag: {'FULL': {'spur': None, 'tau': None, 'grid19': summarize_against_full(full_refs[tag], full_refs[tag])}}
        for tag in ('w_main', 'w2', 'w3')
    }
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(continue_unit_freq, tsk) for tsk in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            tag, unit, rows, n_direct, n_br, dt = fut.result()
            summ = summarize_against_full(rows, full_refs[tag])
            ginfo = gt[tag].get(unit, {})
            part_b_summary[tag][unit] = {'spur': ginfo.get('spur'), 'tau': ginfo.get('tau'), 'grid19': summ, 'rows19': rows}
            sp_s = '--' if ginfo.get('spur') is None else f"{ginfo['spur']:2d}"
            print(
                f"  ({i:2d}/{len(tasks)}) [{tag:6s}] {unit:8s} spur={sp_s}: cov={summ['n_covered']:2d}/19 "
                f"spurUnst={summ['n_spurious_unst']}/{summ['n_full_stable']} "
                f"agree={summ['stab_agree']:.3f} kinds={','.join(summ['spurious_instab_kinds']) or '-'} "
                f"(direct={n_direct}, br={n_br}, {dt:.1f}s)",
                flush=True,
            )

    out = {'part_a': res_a, 'part_b': part_b_summary, 'elapsed_s': time.time() - t0}
    json.dump(out, open(H / 'results_1c_exact_continuation.json', 'w'), indent=2)
    print(f'\n=== 1C COMPLETE IN {out["elapsed_s"]:.1f}s ===')


if __name__ == '__main__':
    main()
