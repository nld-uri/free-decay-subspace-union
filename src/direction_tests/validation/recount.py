"""Independent recount of the 7-8 Dec 2026 tests from their per-record CSVs. No December code is imported."""
import csv,collections as C,sys
from pathlib import Path
D=Path(sys.argv[1]); rd=lambda p:list(csv.DictReader(open(D/p)))
AP={'CH','QP','UND'}; per=lambda t:t[:1]=='P' and t[1:].isdigit()
print('== membrane'); r=rd('membrane_rotation/records_scored.csv')
key=C.Counter((x['case'],x['unit'],x['j'],x['ic']) for x in r); print('rows',len(r),'duplicate keys',sum(v>1 for v in key.values()),'units',len({k[:2] for k in key}),'per unit',set(C.Counter(k[:2] for k in key).values()))
def mem(case,unit):
    s=[x for x in r if x['case']==case and x['unit']==unit and float(x['A'])>=100]
    b=[x for x in s if per(x['full'])]; sp=[x for x in b if x['red'] in AP]
    sc=[float(x['score']) for x in s if x['score']!='']; al=[float(x['score']) for x in r if x['case']==case and x['unit']==unit and x['score']!='']
    ra=[x for x in s if x['full'] in('CH','QP')]
    return len(sp),len({x['j'] for x in sp}),len(b),len({x['j'] for x in b}),sum(al)/len(al),sum(sc)/len(sc),sum(x['red'] in('CH','QP') for x in ra),len(ra)
for case in('M1','M2'):
    us=sorted({x['unit'] for x in r if x['case']==case and not x['unit'].startswith('SW_')})
    for u in us: m=mem(case,u); print(case,u.ljust(18),'spur %d rec %d amp of %d/%d tau %.3f tau_hi %.3f real-ap %d/%d'%m)
print('== p_sweep'); r=rd('p_sweep/per_record.csv'); T=C.defaultdict(set);N=C.Counter()
for x in r:
    if x['unit'].startswith('chk'): continue
    N[x['family'],int(x['P'])]+=1
    if per(x['full_type']) and x['red_type'] in AP: T[x['family'],int(x['P'])].add(x['j'])
F=['MF3','U','MF2','MT','MD','POD','SOD','CB','MS2']; fam={k[0] for k in N}; print(fam,set(N.values()))
for P in range(9,17): print(P,[ (len(T[f,P]) if (f,P) in N else None) for f in F])
for nm in('g_knockout','leverage_placebo'):
    print('==',nm); r=rd(nm+'/new_records.csv'); full={}
    for b in sorted({x['basis'] for x in r}):
        s=[x for x in r if x['basis']==b]; st=[x for x in s if float(x['A'])>=50 ]
        base=[x for x in st if per(x['full_type'])]; sp=[x for x in base if x['rom_type'] in AP]; sc=[float(x['score']) for x in s if x['score']]
        dv=sum(x['rom_type']=='DIV' for x in s); ra=[x for x in st if x['full_type'] in('CH','QP')]
        print(b.ljust(14),len(s),'spur',len(sp),'amp',len({x['j'] for x in sp}),'of',len(base),len({x['j'] for x in base}),'tau %.4f'%(sum(sc)/len(sc)),'DIV',dv,'real-ap',sum(x['rom_type'] in('CH','QP') for x in ra),'/',len(ra))
print('== lift'); r=rd('lift_and_duration/lift_records.csv'); print(len(r),C.Counter((x['lift_type'],x['lift_periodic'],x['lift_div']) for x in r)); print('same orbit',sum(x['same_solution_as_full_census']=='1' for x in r),'max same dist',max(float(x['dist_to_full_census_orbit']) for x in r if x['same_solution_as_full_census']=='1'),'max mult',max(float(x['lift_mult_max']) for x in r if x['lift_mult_max']))
d=rd('lift_and_duration/duration_records.csv'); print(len(d),list(d[0])[:22]); 
