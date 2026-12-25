import csv,glob,collections as C
AP={'CH','NP','QP','UND'};per=lambda t:t[:1]=='P' and t[1:].isdigit()
for grp in('membrane','sweep','placebo','lift','holdout','rot2'):
    r=[x for f in sorted(glob.glob(f'out/{grp}_*.csv')) for x in csv.DictReader(open(f))]
    if not r: continue
    same=sum((x['stored']==x['mine']) or (x['stored'] in AP and x['mine'] in AP) for x in r)
    print('==',grp,len(r),'records; same class',same,'nan/diverged',sum(x['lyap']=='nan' and not per(x['mine']) for x in r))
    U=C.defaultdict(list); [U[x['kind'],x['unit'] if grp!='lift' else 'lifts'].append(x) for x in r]
    for k in sorted(U):
        s=[x for x in U[k] if per(x['full'])]
        d=[(int(x['j']),x['stored'],x['mine']) for x in U[k] if not((x['stored']==x['mine']) or (x['stored'] in AP and x['mine'] in AP))]
        print(k,'n',len(U[k]),'spurious amplitudes stored',sum(x['stored'] in AP for x in s),'mine',sum(x['mine'] in AP for x in s),'differences',d)
