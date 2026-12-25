import json,collections
c=collections.defaultdict(collections.Counter);w=collections.Counter()
for l in open('progress.log'):
    r=json.loads(l);c[r['unit']][r['type']]+=1;w[r['unit']]+=r['sec']
for u in c:print(u,sum(c[u].values()),dict(c[u]),round(w[u]))
