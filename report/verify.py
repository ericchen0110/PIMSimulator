"""Check the reported comparisons and print ratios from the packaged CSVs."""
from pathlib import Path
from csv import DictReader
from statistics import geometric_mean as gm

def read(name):
    with (Path(__file__).parent / 'data' / (name + '.csv')).open() as file:
        return list(DictReader(file))

profiles = ['baseline', 'indexed-gather', 'independent-pim-control', 'skip-inactive-lane',
            'sparse-aware-mem-scheduling', 'bank-aware-mapping', 'combined', 'combined-predicated']
base = read('baseline')
assert len(base) == 30
# Generators with identical behavior for these cases, before conversion to CSR.
pattern = {'sequential':'banded'}
distinct = {}
for i, row in enumerate(base):
    key = tuple(row[k] for k in ('rows','cols','nnz','seed','system_config'))
    distinct.setdefault((key,pattern.get(row['pattern'],row['pattern'])),i)
assert len(distinct) == 23
e, p = 'estimated_total_energy_pj', 'estimated_average_power_mw'
def ratio(a,b,k):
    return float(a[k])/float(b[k])
def mean(a,b,k):
    return gm(ratio(x,y,k) for x,y in zip(a,b,strict=True))
print('Synthetic cases: speedup / wins / relative energy / power / lane MACs / distinct-case speedup')
for profile in profiles:
    rows = read(profile)
    assert len(rows) == 30
    for left,right in zip(base,rows):
        assert all(left[k] == right[k] for k in ('name','rows','cols','nnz','seed','system_config','energy_model'))
        assert right['useful_macs'] == right['nnz']
        assert int(right['cycles']) == int(right['execution_cycles']) + int(right['readback_cycles'])
    speed = [ratio(x,y,'cycles') for x,y in zip(base,rows)]
    print(profile, f'{gm(speed):.4f}',sum(v>1 for v in speed),
          *(f'{mean(rows,base,k):.4f}' for k in (e,p,'lane_macs')),
          f'{gm(speed[i] for i in distinct.values()):.4f}')
    if profile != 'combined-predicated':
        config = [r for r in read('sweep') if all(rows[0][k] == r[k] for k in ('mapping','control','gather','scheduler'))]
        assert len(config)==1 and int(config[0]['cases'])==30
        assert abs(gm(speed)-float(config[0]['geomean_speedup'])) < 1e-8
assert len(read('sweep')) == 48
combined = read('combined')
pred = read('combined-predicated')
assert all(x['cycles']==y['cycles'] for x,y in zip(combined,pred))
print('Adding predication: relative energy and lane MACs',mean(pred,combined,e),mean(pred,combined,'lane_macs'))
print('Real SpMV: recurring speedup / with setup / relative energy / power')
matrices = {}
for r in read('real'):
    matrices.setdefault(r['name'],{})[r['profile']]=r
    assert r['nnz']==r['useful_macs']
def total(r):
    return int(r['cycles'])+int(r['setup_cycles'])
for name,d in matrices.items():
    l,r = d['baseline'],d['combined']
    assert all(l[k]==r[k] for k in ('rows','cols','nnz','system_config','energy_model'))
    print(name,ratio(l,r,'cycles'),total(l)/total(r),ratio(r,l,e),ratio(r,l,p))
graph = read('pagerank')
pr = [[r for r in graph if r['profile']==profile] for profile in ('baseline','combined')]
assert all(len(rows)==3 for rows in pr)
for x,y in zip(*pr):
    assert x['iteration']==y['iteration'] and x['reference_l1_error']==y['reference_l1_error']
    assert float(x['reference_l1_error']) <= .02
cycles = [sum(int(r['cycles']) for r in rows) for rows in pr]
totals = [c+int(rows[0]['setup_cycles']) for c,rows in zip(cycles,pr)]
print('PageRank: recurring and with setup',cycles[0]/cycles[1],totals[0]/totals[1])
