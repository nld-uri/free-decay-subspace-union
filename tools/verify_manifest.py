"""Verify every data file listed in MANIFEST.sha256 against DATA_ROOT.

Usage:  python tools/verify_manifest.py [--git-only]
--git-only checks only the files shipped in git (the Zenodo tarball not yet extracted).
"""
import hashlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import paths as PT

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

rows = []
for line in (PT.REPO / 'MANIFEST.sha256').read_text().splitlines():
    if line.strip() and not line.startswith('#'):
        digest, where, rel = line.split(None, 2)
        rows.append((digest, where, rel))
git_only = '--git-only' in sys.argv
ok = bad = missing = 0
for digest, where, rel in rows:
    if git_only and where != 'git':
        continue
    p = PT.DATA / rel
    if not p.exists():
        missing += 1; print('MISSING', where, rel); continue
    if sha(p) == digest:
        ok += 1
    else:
        bad += 1; print('MISMATCH', where, rel)
print(f'{ok} ok, {bad} mismatched, {missing} missing (DATA_ROOT={PT.DATA})')
sys.exit(1 if bad or missing else 0)
