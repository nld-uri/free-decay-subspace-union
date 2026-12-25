"""Single configuration of every data and output location.

DATA_ROOT    stored inputs and results (default: <repo>/data). Small files ship in git;
             extract the Zenodo data tarball into the same folder for the large records.
OUTPUT_ROOT  where every script writes (default: <repo>/output), with the same layout as
             DATA_ROOT, so stored results are never overwritten.
STUDY_ROOT   working tree of the frozen census/continuation engine (default: DATA_ROOT/study).
             The engine reads and writes inside it; point it at a copy to recompute.
NCVD_PATH    optional folder containing the ncvd package (NCVD toolbox, python/), if the
             toolbox is not installed in the environment.
"""
import os, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('DATA_ROOT', REPO / 'data')).expanduser().resolve()
OUT = Path(os.environ.get('OUTPUT_ROOT', REPO / 'output')).expanduser().resolve()
STUDY = Path(os.environ.get('STUDY_ROOT', DATA / 'study')).expanduser().resolve()

EXPL = DATA / 'exploration'            # identified shapes and candidate diagnostics of the accepted free decay
FREEDECAY = DATA / 'freedecay'         # accepted free-decay record and full-model census used for release energy and seeds
CENSUS = STUDY / 'results' / 'census'  # five-history census records: FULL, U12a, MT12, MD12, POD12
LADDER_REST = DATA / 'ladder_rest'     # rest-start records of the P = 9..12 ladder
VARIANT_REST = DATA / 'variant_rest'   # rest-start records of the second-release variants

SRC = REPO / 'src'
ENGINE_CODE = SRC / 'engine' / 'code'
ENGINE_VENDOR = SRC / 'engine' / 'vendor'

SOD = DATA / 'sod_comparator'          # SOD and exchange bases, their census, transfer census, probe, continuation
APRIORI = DATA / 'apriori_comparator'  # bases built from the model (three shapes, FP12, CB12, M10S2, M10U2), census, transfer, continuation
PROBE = DATA / 'distributed_probe'     # distributed-nonlinearity probe records
STAGE1 = DATA / 'stage1_mechanisms'    # Stage 1 mechanisms (balanced realization BR12, noise/blind, exact stability)
DIRECTIONS = DATA / 'direction_tests'  # direction, size, lift and membrane-rotation tests of 7-8 Dec 2026
SSM = DATA / 'ssm_comparator'          # spectral-submanifold models (SSMTool 2.6): coefficients, scores, census
STAGE2 = DATA / 'stage2_membrane'      # Stage 2 second-structure benchmark (2D FE membrane M1/M2 & FE beam probe)


# ---------------------------------------------------------------------------------------------------------------
# The study scripts address files relative to the workspace folders in which they were written. PB maps those
# folder names to the archive layout, so the scripts keep their original relative paths:
#   PB / 'bundle_svd_check_2026-11-12/ladder_bases.npz'  ->  DATA_ROOT/ladder_bases.npz
#   PB / 'sod_comparator_2026-11-15' / 'census'          ->  DATA_ROOT/sod_comparator/census
# Reading goes through PB; every write goes through w(), which sends the path to OUTPUT_ROOT.
def _legacy():
    return [
        (('bundle_svd_check_2026-11-12', 'shadow_study'), STUDY),
        (('bundle_svd_check_2026-11-12', 'census12'), CENSUS),
        (('bundle_svd_check_2026-11-12',), DATA),
        (('fix_exploration_2026-11-10', 'full_revised_study'), STUDY),
        (('fix_exploration_2026-11-10', 'results'), EXPL),
        (('sod_comparator_2026-11-15', 'code'), SRC / 'comparators_sod'),
        (('sod_comparator_2026-11-15',), SOD),
        (('apriori_comparator_2026-11-16', 'code'), SRC / 'comparators_apriori'),
        (('apriori_comparator_2026-11-16',), APRIORI),
        (('distributed_probe_2026-11-17', 'code'), SRC / 'distributed_probe'),
        (('distributed_probe_2026-11-17',), PROBE),
        (('stage1_mechanisms_2026-12-06',), STAGE1),
        (('stage2_fe_beam_2026-12-06',), STAGE2),
        (('part2_compute_2026-12-07',), DIRECTIONS),
        (('ssm_comparator_2026-12-24',), SSM),
        (('code_archive_v1', 'data'), DATA),
        (('code_archive_v1', 'src'), SRC),
        (('manuscript_U12_2026-11-14',), OUT / 'manuscript'),
    ]


_WHOLE = ('sod_comparator_2026-11-15', 'apriori_comparator_2026-11-16', 'distributed_probe_2026-11-17',
          'stage1_mechanisms_2026-12-06', 'stage2_fe_beam_2026-12-06', 'part2_compute_2026-12-07', 'ssm_comparator_2026-12-24')


class _Workspace:
    """Stand-in for the parent folder of the study workspaces; '/' resolves to an archive path."""
    def __init__(self, parts=()):
        self.parts = tuple(parts)

    def __truediv__(self, rel):
        parts = self.parts + tuple(x for x in str(rel).split('/') if x)
        table = _legacy()
        for pre, target in table:
            if pre == parts and len(pre) == 1 and pre[0] in _WHOLE:
                return target                             # a whole comparator workspace, e.g. 'sod_comparator_2026-11-15'
        if any(len(pre) > len(parts) and pre[:len(parts)] == parts for pre, _ in table):
            return _Workspace(parts)                      # e.g. 'bundle_svd_check_2026-11-12' alone: resolve on the next '/'
        for pre, target in table:
            if parts[:len(pre)] == pre:
                return target.joinpath(*parts[len(pre):])
        raise KeyError('no archive location for ' + '/'.join(parts))

    def __repr__(self):
        return 'PB/' + '/'.join(self.parts)


PB = _Workspace()


def w(path):
    """Write location for a path under DATA_ROOT or STUDY_ROOT: the same relative path under OUTPUT_ROOT."""
    path = Path(path)
    for base, sub in ((STUDY, Path('study')), (DATA, Path('.'))):
        try:
            rel = path.resolve().relative_to(base)
        except ValueError:
            continue
        target = OUT / sub / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        return target
    return path                                           # already outside the stored data


def out(*parts):
    """Output folder (created) under OUTPUT_ROOT."""
    p = OUT.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def import_ncvd():
    """Import the NCVD toolbox (10.5281/zenodo.24046838), optionally from NCVD_PATH."""
    extra = os.environ.get('NCVD_PATH')
    if extra and extra not in sys.path:
        sys.path.insert(0, extra)
    import ncvd
    return ncvd


def wait_for_load(limit=12.0, poll=20.0):
    """Block until the 1-minute load average is below limit (the study's launch gate)."""
    while os.getloadavg()[0] >= limit:
        time.sleep(poll)
