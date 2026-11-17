"""Reorder references.tex into first-citation order of union_basis_U12.tex and drop entries that are not cited.
Prints the dropped keys; the previous file is kept in archive/ by the caller."""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1])); import paths as PT
import re
from pathlib import Path
ROOT = _pl.Path(_sys.argv[1]) if len(_sys.argv) > 1 else PT.out('manuscript')   # folder with union_basis_U12.tex and references.tex
tex = (ROOT / 'union_basis_U12.tex').read_text(); ref = (ROOT / 'references.tex').read_text()
order = []
for m in re.finditer(r'\\cite(?:\[[^\]]*\])?\{([^}]*)\}', tex):
    for k in m.group(1).split(','):
        k = k.strip()
        if k not in order: order.append(k)
head, body = ref.split(r'\begin{thebibliography}{99}', 1); body, tail = body.split(r'\end{thebibliography}', 1)
parts = re.split(r'(?=\\bibitem\{)', body); pre = parts[0]
items = {re.match(r'\\bibitem\{([^}]*)\}', p).group(1): p.strip() + '\n' for p in parts[1:]}
missing = [k for k in order if k not in items]; assert not missing, missing
dropped = [k for k in items if k not in order]
out = head + r'\begin{thebibliography}{99}' + pre.rstrip('\n') + '\n\n' + '\n'.join(items[k] for k in order) + '\n' + r'\end{thebibliography}' + tail
(ROOT / 'references.tex').write_text(out)
print(len(order), 'cited, in first-citation order; dropped:', ', '.join(dropped))
