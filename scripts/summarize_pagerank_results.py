#!/usr/bin/env python3
"""Validate matching full-graph experiments and compare simulated service times."""
import csv
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys


def write_manifest(prefix):
    root = Path(__file__).resolve().parents[1]
    system = os.environ.get('PAGERANK_SYSTEM_CONFIG', 'data/pagerank/system_hbm_16ch_quiet.ini')
    model = os.environ.get('PAGERANK_ENERGY_MODEL', 'data/sparse_matrices/pim_energy_example.txt')
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    manifest = {
        'branch': subprocess.check_output(['git', 'branch', '--show-current'], cwd=root, text=True).strip(),
        'base_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'graph_url': 'https://snap.stanford.edu/data/web-Stanford.txt.gz',
        'graph_archive_sha256': digest(root / 'data/pagerank/web-Stanford.txt.gz'),
        'system_config': system, 'system_config_sha256': digest(root / system),
        'energy_model_file': model, 'energy_model_sha256': digest(root / model),
        'iterations': int(os.environ.get('PAGERANK_ITERATIONS', '3')),
        'mac_cycles': int(os.environ.get('PAGERANK_MAC_CYCLES', '1')),
        'damping': 0.85, 'initial_rank': 'uniform 1/N', 'iteration_policy': 'fixed Jacobi',
        'precision': 'scalar FP32; exact CPU FP32 validation; FP64 quality reference',
        'host_storage_index': (os.environ.get('PIM_FAST_STORAGE') or '1') == '1',
        'executable_sha256': digest(root / 'sim'),
        'implementation_sha256': {name: digest(root / name) for name in
            ('Sconstruct', 'src/Bank.cpp', 'src/Bank.h', 'src/SparsePIM.cpp',
             'src/SparsePIM.h', 'src/tests/PageRankTestCases.cpp')},
    }
    Path(f'{prefix}_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def summarize(prefix):
    prefix = Path(prefix)
    runs = {}
    for mode in ('lockstep', 'independent'):
        with Path(f'{prefix}_{mode}.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        if not rows or any(row['control'] != mode for row in rows):
            raise ValueError(f'Missing/invalid {mode} measurements')
        if [int(row['iteration']) for row in rows] != list(range(1, len(rows) + 1)):
            raise ValueError('Incomplete iteration sequence')
        runs[mode] = rows
    manifest = json.loads(Path(f'{prefix}_manifest.json').read_text())
    old, new = runs['lockstep'], runs['independent']
    if len(old) != manifest['iterations']:
        raise ValueError('Results do not complete the manifest iteration count')
    if len(old) != len(new):
        raise ValueError('Different iteration counts')
    for baseline, candidate in zip(old, new):
        for field in ('iteration', 'nodes', 'edges', 'mac_cycles', 'physical_blocks',
                      'macs', 'reads', 'writes', 'energy_model'):
            if baseline[field] != candidate[field]:
                raise ValueError(f'Unmatched work/configuration: {field}')
    # Exact equality is expected: the policy changes progress, not row accumulation order.
    rank_files = [Path(f'{prefix}_{mode}.f32').read_bytes() for mode in runs]
    expected_bytes = int(old[0]['nodes']) * 4
    if any(len(blob) != expected_bytes for blob in rank_files) or rank_files[0] != rank_files[1]:
        raise ValueError('Final PageRank vectors differ or have incorrect dimensions')
    report = {'graph': 'SNAP/web-Stanford', 'nodes': int(old[0]['nodes']),
              'edges': int(old[0]['edges']), 'iterations': len(old),
              'final_rank_sha256': hashlib.sha256(rank_files[0]).hexdigest(),
              'identical_policy_outputs': True,
              'timing_scope': 'simulated DRAM/PIM service; host arithmetic is unmodeled',
              'energy_model': old[0]['energy_model'],
              'convergence_claimed': False, 'manifest': manifest}
    for mode, rows in runs.items():
        result = {field: sum(int(row[field]) for row in rows) for field in
                  ('staging_cycles', 'compute_cycles', 'readback_cycles', 'recurring_cycles',
                   'reads', 'writes', 'macs', 'barrier_block_cycles')}
        result['setup_cycles'] = int(rows[0]['setup_cycles'])
        result['setup_plus_recurring_cycles'] = result['setup_cycles'] + result['recurring_cycles']
        result['runtime_ns'] = sum(float(row['runtime_ns']) for row in rows)
        result['estimated_energy_pj'] = sum(float(row['estimated_energy_pj']) for row in rows)
        result['estimated_average_power_mw'] = result['estimated_energy_pj'] / result['runtime_ns']
        for field in ('reference_l1_error', 'rank_mass', 'l1_residual'):
            result['final_' + field] = float(rows[-1][field])
        report[mode] = result
    a, b = report['lockstep'], report['independent']
    report['compute_speedup'] = a['compute_cycles'] / b['compute_cycles']
    report['recurring_speedup'] = a['recurring_cycles'] / b['recurring_cycles']
    report['setup_plus_recurring_speedup'] = a['setup_plus_recurring_cycles'] / b['setup_plus_recurring_cycles']
    report['estimated_energy_reduction_pct'] = 100 * (1 - b['estimated_energy_pj'] / a['estimated_energy_pj'])
    report['estimated_average_power_reduction_pct'] = 100 * (1 - b['estimated_average_power_mw'] / a['estimated_average_power_mw'])
    Path(f'{prefix}_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--manifest':
        write_manifest(sys.argv[2])
    elif len(sys.argv) == 2:
        summarize(sys.argv[1])
    else:
        sys.exit('usage: summarize_pagerank_results.py [--manifest] RESULT_PREFIX')
