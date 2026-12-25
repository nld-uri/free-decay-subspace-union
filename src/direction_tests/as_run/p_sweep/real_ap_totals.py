"""Totals of real-chaos reproduction per family over all sizes, from summary_by_basis.csv."""
import csv, collections
S = [s for s in csv.DictReader(open('summary_by_basis.csv')) if s['group'] in ('g-holding', 'g-holding-secondary', 'standard')]
a = collections.defaultdict(lambda: [0, 0])
for s in S:
    a[s['family']][0] += int(s['real_aperiodic_reproduced']); a[s['family']][1] += int(s['n_full_aperiodic'])
print({k: f'{v[0]}/{v[1]}' for k, v in a.items()})
print(sorted([(int(s['spurious_aperiodic']), s['family']) for s in S if s['P'] == '9'], reverse=True))
