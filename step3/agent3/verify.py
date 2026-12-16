"""Verify the explicit adjacency model against the accepted full baseline."""
import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE / 'source'
BASELINE = ROOT / 'step2/agent2/baseline-seed2026'
CHECKPOINT = BASELINE / 'output/models/STGCN-9150'
GRAPH_ARTIFACTS = ROOT / 'step2/agent3/artifacts'
sys.path.insert(0, str(SOURCE))  # required by the embedded Windows Python
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import tensorflow as tf

from graph_inputs import SPEED_CSV, file_sha256, load_pems_graph, read_array, read_graph_manifest
from models.base_model import build_model
from models.tester import multi_pred
from utils.graph_tools import (array_hash, distance_adjacency, graph_statistics,
                               prepare_supports, random_matched)


ATOL, RTOL = 1e-6, 1e-5
SPATIAL_OPS = ('stn_block_0_in/MatMul', 'stn_block_1_in/MatMul')
FEATURE_NAMES = (
    'stn_block_0_in/MatMul_1:0', 'stn_block_1_in/MatMul_1:0',
    'layer_norm_0/add_1:0', 'layer_norm_1/add_1:0', 'layer_norm_output_layer/add_1:0',
)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def session_config():
    return tf.ConfigProto(device_count={'GPU': 0}, intra_op_parallelism_threads=2,
                          inter_op_parallelism_threads=2)


def compare(reference, candidate, context, exact=False):
    assert reference.shape == candidate.shape, context
    assert np.isfinite(reference).all() and np.isfinite(candidate).all(), context
    if exact:
        assert array_hash(reference) == array_hash(candidate), context
    expected = reference.astype(np.float64)
    error = np.abs(candidate.astype(np.float64) - expected)
    norm = float(np.linalg.norm(expected.ravel()))
    allowed = 0 if exact else ATOL + RTOL * np.abs(expected)
    assert np.all(error <= allowed), (context, float(error.max()))
    return {'shape': list(reference.shape), 'max_abs': float(error.max()),
            'mean_abs': float(error.mean()),
            'relative_l2': float(np.linalg.norm(error.ravel()) / norm) if norm else None}


def loss_difference(old, new, target):
    old_pred, new_pred, target = (a.astype(np.float64) for a in (old['prediction'],
                                                               new['prediction'], target))
    error = old_pred - target
    delta = new_pred - old_pred
    old_reference = 0.5 * np.sum(error ** 2)
    new_reference = 0.5 * np.sum((new_pred - target) ** 2)
    prediction_bound = float(np.sum(np.abs(error * delta)) + 0.5 * np.sum(delta ** 2))
    old_roundoff = float(abs(old['loss'] - old_reference))
    new_roundoff = float(abs(new['loss'] - new_reference))
    # Check each TF subtraction/reduction against a float64 recomputation.
    # n*eps is a conservative bound for serial float32 summation of n squares.
    roundoff_factor = (target.size + 4) * np.finfo(np.float32).eps
    assert old_roundoff <= roundoff_factor * old_reference
    assert new_roundoff <= roundoff_factor * new_reference
    bound = prediction_bound + old_roundoff + new_roundoff
    difference = abs(old['loss'] - new['loss'])
    assert np.isfinite(difference) and difference <= bound + np.finfo(np.float64).eps * max(
        1, old_reference, new_reference)
    return {'baseline_loss': old['loss'], 'adapted_loss': new['loss'],
            'absolute_difference': difference, 'prediction_bound': prediction_bound,
            'baseline_float32_arithmetic_error': old_roundoff,
            'adapted_float32_arithmetic_error': new_roundoff, 'bound': bound}


def run_batches(sess, windows, fixture, prediction, loss, features):
    result = {}
    for batch in fixture['batches']:
        seq = windows[batch['start']:batch['stop']]
        pred, loss_value, *values = sess.run(
            [prediction, loss, *features],
            {'data_input:0': seq[:, :fixture['n_his'] + 1], 'keep_prob:0': fixture['keep_probability']}
        )
        # Exercise the saved author's production recursive loop for each group.
        steps = fixture['autoregressive_steps']
        roll, size = multi_pred(sess, prediction, seq, len(seq), fixture['n_his'],
                                steps, np.arange(steps))
        assert size == batch['size'] and np.array_equal(pred, roll[0])
        result[batch['name']] = {'prediction': pred, 'loss': float(loss_value),
                                 'features': dict(zip(FEATURE_NAMES, values)), 'recursive': roll}
    return result


def compare_batches(old, new, fixture, windows, exact=False):
    result = {}
    for batch in fixture['batches']:
        name = batch['name']
        left, right = old[name], new[name]
        target = windows[batch['start']:batch['stop'], fixture['n_his']]
        result[name] = {
            'one_step': compare(left['prediction'], right['prediction'], name, exact),
            'loss': loss_difference(left, right, target),
            'features': {key: compare(value, right['features'][key], name + '/' + key, exact)
                         for key, value in left['features'].items()},
            'recursive_by_step': {
                str(i + 1): compare(ref, got, '%s/step%d' % (name, i + 1), exact)
                for i, (ref, got) in enumerate(zip(left['recursive'], right['recursive']))
            },
        }
        if exact:
            assert result[name]['loss']['absolute_difference'] == 0
    return result


def verify_provenance():
    source_manifest = read_json(BASELINE / 'source-manifest.json')
    for record in source_manifest['files']:
        assert file_sha256(ROOT / record['path']) == record['sha256'], record['path']
    records = read_json(BASELINE.parent / 'evidence-hashes.json')['files']
    expected = {record['path']: record['sha256'] for record in records}
    artifacts = [CHECKPOINT.with_suffix(suffix) for suffix in (
        '.meta', '.index', '.data-00000-of-00001')]
    artifacts += [BASELINE / name for name in (
        'manifest.json', 'original-graph.npz', 'equivalence-input.npz', 'variable-hashes.json')]
    verified = {}
    for path in artifacts:
        relative = path.relative_to(ROOT).as_posix()
        verified[relative] = file_sha256(path)
        assert verified[relative] == expected[relative], relative
    assert read_json(BASELINE / 'manifest.json')['upstream_commit'] == source_manifest['upstream_commit']
    return verified


def variable_records(sess, variables):
    return {var.name: {'shape': list(value.shape), 'dtype': str(value.dtype),
                       'array_sha256': array_hash(value)}
            for var, value in zip(variables, sess.run(variables))}


def spatial_signature(graph, kernel):
    signature = {}
    for name in SPATIAL_OPS:
        multiply = graph.get_operation_by_name(name)
        assert multiply.type == 'MatMul' and multiply.inputs[1] is kernel, name
        signature[name] = kernel.name
    return signature


def baseline_reference(windows, fixture):
    graph = tf.Graph()
    with graph.as_default():
        saver = tf.train.import_meta_graph(str(CHECKPOINT) + '.meta', clear_devices=True)
    features = [graph.get_tensor_by_name(name) for name in FEATURE_NAMES]
    kernels = graph.get_collection('graph_kernel')
    assert len(kernels) == 1
    signature = spatial_signature(graph, kernels[0])
    loss = graph.get_tensor_by_name('L2Loss_2:0')
    prediction, = graph.get_collection('y_pred')
    variables = graph.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES)
    exported_hashes = read_json(BASELINE / 'variable-hashes.json')
    with tf.Session(graph=graph, config=session_config()) as sess:
        saver.restore(sess, str(CHECKPOINT))
        values = sess.run(variables)
        for var, value in zip(variables, values):
            # Agent 2 stores the SHA256 of raw value bytes.
            assert hashlib.sha256(value.tobytes()).hexdigest() == exported_hashes[var.name]
        global_step = int(sess.run(graph.get_tensor_by_name('Variable:0')))
        assert global_step == 9150
        handoff = np.load(str(BASELINE / 'equivalence-input.npz'), allow_pickle=False)
        with handoff:
            got_pred, got_loss = sess.run([prediction, loss], {
                'data_input:0': handoff['input'], 'keep_prob:0': 1.0
            })
            compare(handoff['prediction'], got_pred, 'agent 2 handoff')
            compare(handoff['loss'], np.asarray(got_loss), 'agent 2 handoff loss')
        record = {'batches': run_batches(sess, windows, fixture, prediction, loss, features),
                  'kernel': sess.run(kernels[0]), 'spatial_kernel_inputs': signature,
                  'variables': variable_records(sess, variables), 'global_step': global_step,
                  'prediction_tensor': prediction.name, 'loss_tensor': loss.name}
        repeated = run_batches(sess, windows, fixture, prediction, loss, features)
    return record, compare_batches(record['batches'], repeated, fixture, windows, exact=True)


def build_adapted(adjacency, manifest, poison_collection=False):
    config = SimpleNamespace(**manifest['execution_config'])
    graph = tf.Graph()
    with graph.as_default():
        x = tf.placeholder(tf.float32, [None, config.n_his + 1, config.n_route, 1], name='data_input')
        keep_prob = tf.placeholder(tf.float32, name='keep_prob')
        if poison_collection:
            tf.add_to_collection('graph_kernel', tf.constant(0.0, name='obsolete_graph_kernel'))
        loss, prediction = build_model(x, config.n_his, config.ks, config.kt,
                                       manifest['blocks'], keep_prob, adjacency)
        saver = tf.train.Saver(var_list=tf.trainable_variables())
    kernel = graph.get_tensor_by_name('chebyshev_supports:0')
    signature = spatial_signature(graph, kernel)
    assert len(graph.get_collection('graph_kernel')) == int(poison_collection)
    return graph, saver, loss, prediction, kernel, signature


def run_adapted(adjacency, manifest, windows, fixture, reference_variables, mode='batches'):
    graph, saver, loss, prediction, kernel, signature = build_adapted(
        adjacency, manifest, poison_collection=(mode == 'random')
    )
    features = [graph.get_tensor_by_name(name) for name in FEATURE_NAMES]
    with tf.Session(graph=graph, config=session_config()) as sess:
        saver.restore(sess, str(CHECKPOINT))
        assert variable_records(sess, graph.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES)) == reference_variables
        actual_kernel = sess.run(kernel)
        result = {'kernel': actual_kernel, 'spatial_kernel_inputs': signature,
                  'prediction_tensor': prediction.name, 'loss_tensor': loss.name}
        if mode == 'batches':
            result['batches'] = run_batches(sess, windows, fixture, prediction, loss, features)
        else:
            sample = windows[:1, :fixture['n_his'] + 1]
            feed = {'data_input:0': sample, 'keep_prob:0': 1.0}
            result['prediction'] = sess.run(prediction, feed)
            result['convolutions'] = sess.run(features[:2], feed)
            if mode == 'control':
                result['intervention'] = control_intervention(sess, graph, sample, prediction, feed)
    return result


def control_intervention(sess, graph, sample, prediction, feed):
    result = {'spatial_layers': {}, 'full_model': {}}
    nodes = sample.shape[2]
    challenged = (0, nodes // 2, nodes - 1)
    for index, scope in enumerate(('stn_block_0_in', 'stn_block_1_in')):
        # The first reshape takes the temporal-layer output, also used by the spatial residual.
        spatial_input = graph.get_operation_by_name(scope + '/Reshape').inputs[0]
        spatial_output = graph.get_tensor_by_name(scope + '/Relu:0')
        gconv_output = graph.get_tensor_by_name(FEATURE_NAMES[index])
        actual_input = sess.run(spatial_input, feed)
        origin_spatial, origin_gconv = sess.run([spatial_output, gconv_output], {spatial_input: actual_input})
        records = {}
        for node in challenged:
            shifted = actual_input.copy()
            shifted[:, :, node, :] += np.linspace(0.25, 2.0, shifted.shape[3], dtype=np.float32)
            after_spatial, after_gconv = sess.run([spatial_output, gconv_output], {spatial_input: shifted})
            others = np.arange(nodes) != node
            spatial_delta = np.abs(after_spatial - origin_spatial)
            gconv_delta = np.abs(after_gconv - origin_gconv).reshape(origin_spatial.shape)
            assert np.max(spatial_delta[:, :, others]) == np.max(gconv_delta[:, :, others]) == 0
            assert np.max(spatial_delta[:, :, node]) > 0 and np.max(gconv_delta[:, :, node]) > 0
            records[str(node)] = {'gconv_other_nodes_max_abs': 0.0, 'spatial_other_nodes_max_abs': 0.0,
                                  'gconv_own_node_max_abs': float(np.max(gconv_delta[:, :, node])),
                                  'spatial_own_node_max_abs': float(np.max(spatial_delta[:, :, node]))}
        result['spatial_layers'][scope] = records
    base = sess.run(prediction, feed)
    first_norm = graph.get_tensor_by_name('layer_norm_0/add_1:0')
    original_norm = sess.run(first_norm, feed)
    for node in challenged:
        changed = sample.copy()
        changed[:, :12, node, :] += 3.0
        changed_pred, changed_norm = sess.run([prediction, first_norm],
                                             {'data_input:0': changed, 'keep_prob:0': 1.0})
        other = np.arange(nodes) != node
        pred_diff = float(np.max(np.abs(changed_pred[:, other] - base[:, other])))
        norm_diff = float(np.max(np.abs(changed_norm[:, :, other] - original_norm[:, :, other])))
        result['full_model'][str(node)] = {'prediction_other_nodes_max_abs': pred_diff,
                                           'first_layer_norm_other_nodes_max_abs': norm_diff}
    assert any(item['prediction_other_nodes_max_abs'] > ATOL for item in result['full_model'].values())
    return result


def graph_checks(manifest, graphs, runs, ks):
    proof = {}
    for entry in manifest['graphs']:
        name = entry['name']
        graph = graphs[name]
        adjacency, nodes = graph.adjacency, graph.node_ids
        stats = graph_statistics(adjacency)
        assert stats == entry['statistics'] and np.array_equal(adjacency, adjacency.T)
        assert np.array_equal(nodes, graphs['original'].node_ids)
        assert np.count_nonzero(np.diag(adjacency)) == 0
        tensor = runs[name]['kernel']
        expected = entry['arrays']['supports_float32']
        stored = read_array(ROOT / expected['path'], expected)
        compare(stored, tensor, name + ' supports', exact=True)
        assert tensor.shape == (len(adjacency), ks * len(adjacency))
        blocks = np.split(tensor, ks, axis=1)
        isolated = np.count_nonzero(adjacency, axis=1) == 0
        isolate_other = (isolated[:, None] | isolated[None, :]) & ~np.eye(len(adjacency), dtype=bool)
        assert all(np.count_nonzero(t[isolate_other]) == 0 for t in blocks)
        proof[name] = {'statistics': stats, 'node_order_sha256': graph.node_order_sha256,
                       'generation_seed': entry['generation_seed'],
                       'adjacency_sha256': graph.adjacency_sha256,
                       'adjacency_file': entry['arrays']['adjacency'],
                       'spatial_kernel_inputs': runs[name]['spatial_kernel_inputs'],
                       'kernel_sha256': array_hash(tensor), 'kernel_matches_frozen': True}
    original = graphs['original'].adjacency
    random = graphs['random_matched'].adjacency
    distance_file = ROOT / 'data/PeMSD7-M/PeMSD7_W_228.csv'
    station_file = ROOT / 'upstream/STGCN_IJCAI-18/dataset/PeMSD7_M_Station_Info_228.csv'
    inputs = {r['path']: r['sha256'] for r in manifest['inputs']}
    for path in (distance_file, station_file):
        assert file_sha256(path) == inputs[path.relative_to(ROOT).as_posix()]
    distance = pd.read_csv(distance_file, header=None).values
    stations = pd.read_csv(station_file)
    assert np.array_equal(stations.iloc[:, 0].values, np.arange(len(original)))
    assert np.array_equal(stations['ID'].values, graphs['original'].node_ids)
    assert np.array_equal(original, distance_adjacency(distance))
    assert np.array_equal(random, random_matched(original, seed=proof['random_matched']['generation_seed']))
    upper = np.triu_indices(len(original), 1)
    assert np.array_equal(np.sort(original[upper]), np.sort(random[upper]))
    assert proof['original']['statistics']['density'] == proof['random_matched']['statistics']['density']
    assert not np.any(graphs['no_edges'].adjacency)
    control = np.split(runs['no_edges']['kernel'], ks, axis=1)
    identity = np.eye(len(original), dtype=np.float32)
    assert all(np.array_equal(term, (-1) ** i * identity) for i, term in enumerate(control))
    return proof


def degenerate_checks():
    for nodes in (1, 2, 228):
        for k in (1, 3):
            _, _, kernel, meta = prepare_supports(np.zeros((nodes, nodes)), k)
            assert meta['lambda_max'] == 2
            for i, term in enumerate(np.split(kernel, k, axis=1)):
                np.testing.assert_array_equal(term, (-1) ** i * np.eye(nodes))
    two = np.array([[0.0, 0.6], [0.6, 0.0]])
    _, _, _, meta = prepare_supports(two, 3)
    assert abs(meta['lambda_max'] - 2) <= 1e-12
    partial = np.pad(two, ((0, 1), (0, 1)))
    _, _, kernel, _ = prepare_supports(partial, 3)
    for i, term in enumerate(np.split(kernel, 3, axis=1)):
        np.testing.assert_array_equal(term[2], [0, 0, (-1) ** i])
        np.testing.assert_array_equal(term[:, 2], [0, 0, (-1) ** i])
    for bad in (np.eye(3), np.full((3, 3), np.nan), np.ones((2, 3)), -two,
                np.array([[0.0, 0.6], [0.1, 0.0]])):
        try:
            prepare_supports(bad)
        except ValueError:
            continue
        raise AssertionError('Invalid adjacency was accepted')
    return {'empty_graph_nodes': [1, 2, 228], 'orders_checked': [1, 3],
            'two_nodes_with_edge': True, 'partially_isolated': True, 'invalid_rejected': 5}


def main(output):
    provenance = verify_provenance()
    fixture_path = GRAPH_ARTIFACTS / 'equivalence_inputs.json'
    fixture = read_json(fixture_path)
    windows_path = GRAPH_ARTIFACTS / 'equivalence_windows.npy'
    windows = read_array(windows_path, fixture)
    assert list(windows.shape) == fixture['shape'] and str(windows.dtype) == fixture['dtype']
    assert np.isfinite(windows).all() and {item['split'] for item in fixture['windows']} == {'train', 'val'}
    manifest = read_json(BASELINE / 'manifest.json')
    assert fixture['n_his'] == manifest['execution_config']['n_his'] and fixture['keep_probability'] == 1.0
    np.testing.assert_allclose(
        [fixture['normalization']['mean'], fixture['normalization']['std_population']],
        [manifest['normalization']['mean'], manifest['normalization']['std']], atol=1e-10, rtol=0
    )
    baseline, repeat = baseline_reference(windows, fixture)
    print('Restored and repeated the full baseline', flush=True)
    variables = baseline['variables']
    assert len(variables) == 25 and sum(np.prod(item['shape']) for item in variables.values()) == 333604
    graph_manifest = read_graph_manifest(ROOT)
    assert graph_manifest['upstream_commit'] == manifest['upstream_commit']
    graphs = {entry['name']: load_pems_graph(ROOT, entry['name'], ROOT / SPEED_CSV)
              for entry in graph_manifest['graphs']}
    assert graphs['original'].node_order_sha256 == fixture['node_order_sha256']
    with np.load(str(BASELINE / 'original-graph.npz'), allow_pickle=False) as bundle:
        assert np.array_equal(bundle['adjacency'], graphs['original'].adjacency)
        compare(bundle['supports'], baseline['kernel'], 'saved baseline supports', exact=True)
    runs = {}
    for name, mode in (('original', 'batches'), ('random_matched', 'random'), ('no_edges', 'control')):
        runs[name] = run_adapted(graphs[name].adjacency, manifest, windows, fixture, variables, mode)
        print('Verified graph execution: ' + name, flush=True)
    original = runs['original']
    equivalent = compare_batches(baseline['batches'], original['batches'], fixture, windows)
    repeated_adapted = run_adapted(graphs['original'].adjacency, manifest, windows, fixture, variables)
    compare(original['kernel'], repeated_adapted['kernel'], 'A-B-A kernel', exact=True)
    compare_batches(original['batches'], repeated_adapted['batches'], fixture, windows, exact=True)
    random = runs['random_matched']
    assert array_hash(original['kernel']) != array_hash(random['kernel'])
    a_sample = original['batches']['train_single']
    spatial_deltas = {
        name: float(np.max(np.abs(a_sample['features'][name] - test)))
        for name, test in zip(FEATURE_NAMES[:2], random['convolutions'])
    }
    pred_delta = float(np.max(np.abs(a_sample['prediction'] - random['prediction'])))
    assert min(spatial_deltas.values()) > ATOL and pred_delta > ATOL
    assert array_hash(windows) == fixture['array_sha256']
    result = {
        'status': 'verified_external_graph_and_spatial_control',
        'test_observations_used': False,
        'runtime': {'python': platform.python_version(), 'tensorflow': tf.__version__,
                    'numpy': np.__version__, 'scipy': scipy.__version__, 'device': 'CPU',
                    'inter_op_threads': 2, 'intra_op_threads': 2},
        'checkpoint': CHECKPOINT.relative_to(ROOT).as_posix(),
        'checkpoint_global_step': baseline['global_step'], 'verified_baseline_artifacts': provenance,
        'variables_restored_identically': variables, 'trainable_parameter_count': 333604,
        'inputs': {'fixture': fixture_path.relative_to(ROOT).as_posix(),
                   'fixture_manifest_sha256': file_sha256(fixture_path), 'window_sha256': array_hash(windows),
                   'window_file_sha256': fixture['file_sha256'], 'keep_probability': 1.0,
                   'windows': len(windows), 'batches': fixture['batches'], 'horizons_steps': fixture['horizon_steps']},
        'tensor_mapping': {'prediction': [baseline['prediction_tensor'], original['prediction_tensor']],
                           'loss': [baseline['loss_tensor'], original['loss_tensor']],
                           'features': {name: name for name in FEATURE_NAMES},
                           'baseline_spatial_kernel_inputs': baseline['spatial_kernel_inputs']},
        'tolerance': {'atol': ATOL, 'rtol': RTOL},
        'baseline_repeat': repeat,
        'original_kernel_difference': compare(baseline['kernel'], original['kernel'], 'baseline/adapted supports'),
        'equivalence_by_batch': equivalent,
        'graphs': graph_checks(graph_manifest, graphs, runs, manifest['execution_config']['ks']),
        'degenerate_cases': degenerate_checks(),
        'replacement': {'sequence': ['original', 'random_matched', 'original'],
                        'stale_collection_probe': 'ignored by both actual spatial MatMul inputs',
                        'random_vs_original_spatial_max_abs': spatial_deltas,
                        'random_vs_original_prediction_max_abs': pred_delta,
                        'returned_to_original_bitwise': True},
        'no_edges_control': runs['no_edges']['intervention'],
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('Wrote verification results to ' + output.name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'verification.json')
    main(parser.parse_args().output)
