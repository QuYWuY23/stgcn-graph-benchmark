"""Freeze the three graph candidates and train/validation equivalence inputs."""
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # embedded Python omits the script directory
from graph_tools import (GENERATION_SEED, array_hash, distance_adjacency,
                         graph_statistics, no_edges, prepare_supports, random_matched)

ROOT = HERE.parents[1]
SOURCE = ROOT / 'upstream/STGCN_IJCAI-18'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    config_path = ROOT / 'step1/agent1/first-run-config.json'
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    expected = {'n_route': 228, 'n_his': 12, 'n_pred': 9, 'ks': 3, 'batch_size': 50}
    if any(config['cli'][key] != value for key, value in expected.items()):
        raise ValueError('Reconcile the fixed input specification with the baseline configuration')
    commit = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD']).decode().strip()
    if commit != config['upstream_commit']:
        raise ValueError('Reconcile source commit before preparing graphs')
    data_manifest = json.loads((ROOT / 'step1/agent2/data-manifest.json').read_text(encoding='utf-8-sig'))
    if data_manifest['upstream_commit'] != commit:
        raise ValueError('Data and code provenance commits disagree')
    for record in data_manifest['files']:
        if sha(ROOT / record['path']) != record['sha256']:
            raise ValueError('Data provenance hash mismatch: ' + record['path'])
    out = HERE / 'artifacts'
    out.mkdir(exist_ok=True)
    distance_path = ROOT / 'data/PeMSD7-M/PeMSD7_W_228.csv'
    station_path = SOURCE / 'dataset/PeMSD7_M_Station_Info_228.csv'
    stations = pd.read_csv(station_path)
    ids = stations['ID'].to_numpy(dtype=np.int64)
    assert len(ids) == len(np.unique(ids)) == 228
    assert np.array_equal(stations.iloc[:, 0].values, np.arange(228))
    np.save(str(out / 'node_order.npy'), ids, allow_pickle=False)
    original = distance_adjacency(pd.read_csv(distance_path, header=None).values)
    candidates = {'original': original, 'no_edges': no_edges(228),
                  'random_matched': random_matched(original)}
    graph_records = []
    for name, w in candidates.items():
        scaled, kernel64, kernel32, metadata = prepare_supports(w)
        arrays = {'adjacency': w, 'scaled_laplacian': scaled,
                  'supports_float64': kernel64, 'supports_float32': kernel32}
        paths = {}
        for kind, value in arrays.items():
            path = out / (name + '_' + kind + '.npy')
            np.save(str(path), value, allow_pickle=False)
            paths[kind] = {'path': path.relative_to(ROOT).as_posix(), 'file_sha256': sha(path),
                           'array_sha256': array_hash(value)}
        graph_records.append({'name': name, 'statistics': graph_statistics(w),
                              'transform': metadata, 'arrays': paths,
                              'node_order_sha256': array_hash(ids),
                              'generation_seed': GENERATION_SEED if name == 'random_matched' else None})
    # Load train and validation rows only. Test observations never enter this preparation.
    speed_path = ROOT / 'data/PeMSD7-M/PeMSD7_V_228.csv'
    speed = pd.read_csv(speed_path, header=None, nrows=39 * 288).values
    assert speed.shape == (11232, 228) and np.isfinite(speed).all()
    train = speed[:34 * 288].reshape(34, 288, 228)
    weights = np.convolve(np.ones(268), np.ones(21))
    denominator = 34 * weights.sum() * 228
    mean = float(np.sum(train * weights[None, :, None]) / denominator)
    std = float(np.sqrt(np.sum((train - mean)**2 * weights[None, :, None]) / denominator))
    audit = json.loads((ROOT / 'step1/agent2/data-audit.json').read_text(encoding='utf-8-sig'))
    np.testing.assert_allclose([mean, std], [audit['normalization']['mean'],
                                          audit['normalization']['std_population']], rtol=0, atol=1e-10)
    # Ordinary, full, cross-day and final incomplete validation batches; no tuning.
    groups = [('train_single', 'train', [0]), ('val_full', 'val', list(range(50))),
              ('val_boundary', 'val', [267, 268, 669]),
              ('val_tail', 'val', list(range(1300, 1340)))]
    windows, records, batches = [], [], []
    for name, split, indices in groups:
        begin = len(windows)
        for index in indices:
            day, slot = divmod(index, 268)
            day += 0 if split == 'train' else 34
            start = day * 288 + slot
            raw = speed[start:start + 21]
            assert raw.shape == (21, 228) and slot + 21 <= 288
            windows.append(((raw - mean) / std).astype(np.float32)[:, :, None])
            records.append({'split': split, 'window_index': index, 'day_zero_based': day,
                            'slot': slot, 'row_start': start, 'row_end_exclusive': start + 21})
        batches.append({'name': name, 'start': begin, 'stop': len(windows), 'size': len(indices)})
    fixture = np.stack(windows)
    np.save(str(out / 'equivalence_windows.npy'), fixture, allow_pickle=False)
    write_json(out / 'equivalence_inputs.json', {
        'status': 'prepared_inputs_only; full-baseline model equivalence not executed',
        'shape': list(fixture.shape), 'dtype': str(fixture.dtype), 'n_his': 12,
        'autoregressive_steps': 9, 'horizon_steps': [3, 6, 9],
        'keep_probability': 1.0, 'normalization': {'mean': mean, 'std_population': std},
        'array_sha256': array_hash(fixture), 'file_sha256': sha(out / 'equivalence_windows.npy'),
        'source_speed_sha256': sha(speed_path),
        'node_order_sha256': array_hash(ids), 'batches': batches, 'windows': records,
        'checkpoint': None, 'checkpoint_status': 'agent2 full baseline handoff required; smoke is ineligible'})
    write_json(out / 'graph_manifest.json', {
        'status': 'frozen_candidates_for_coordinator_review_before_any_test_evaluation',
        'upstream_commit': commit, 'reference_config_sha256': sha(config_path),
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'scipy': scipy.__version__, 'pandas': pd.__version__},
        'inputs': [{'path': p.relative_to(ROOT).as_posix(), 'sha256': sha(p)}
                   for p in [distance_path, station_path, speed_path, config_path,
                             ROOT / 'step1/agent2/requirements-lock.txt']],
        'node_order': {'file_sha256': sha(out / 'node_order.npy'), 'array_sha256': array_hash(ids),
                       'limitation': audit['node_order']['limitation']},
        'random_rule': 'one fixed MT19937(seed=314159) G(N,E); E distinct unordered pairs uniformly without replacement; independent permutation of original positive upper-triangle weights; zero diagonal; no rejection by connectivity or quality',
        'random_scope': 'one saved matrix for all training seeds; no inference over random-graph realizations',
        'test_used': False, 'model_changed': False,
        'full_model_no_exchange': 'unresolved: author LayerNorm mixes nodes; graph-only control proven separately',
        'graphs': graph_records})
    with (out / 'graph_statistics.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['graph', 'nodes', 'edges_undirected', 'density', 'isolates', 'degree_min', 'degree_mean', 'degree_max'])
        for record in graph_records:
            s = record['statistics']
            writer.writerow([record['name'], s['nodes'], s['edges_undirected'], s['density'], s['isolates']] + s['degree_min_mean_max'])
    print(json.dumps({'graphs': [{r['name']: r['statistics']} for r in graph_records],
                      'fixture_shape': list(fixture.shape), 'test_used': False}, indent=2))


if __name__ == '__main__':
    main()
