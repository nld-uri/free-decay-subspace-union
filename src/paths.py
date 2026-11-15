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
