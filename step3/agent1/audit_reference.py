"""Verify the accepted baseline and graph candidates before reviewing the adapter."""

import csv
import hashlib
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASELINE = ROOT / 'step2/agent2/baseline-seed2026'
GRAPHS = ROOT / 'step2/agent3/artifacts'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_graphs(baseline_graph):
    manifest = read_json(GRAPHS / 'graph_manifest.json')
    node_order_path = GRAPHS / 'node_order.npy'
    assert file_hash(node_order_path) == manifest['node_order']['file_sha256']
    station_input = next(record for record in manifest['inputs'] if 'Station_Info' in record['path'])
    station_path = ROOT / station_input['path']
    assert file_hash(station_path) == station_input['sha256']
    with station_path.open(encoding='utf-8-sig', newline='') as stream:
        expected_order = [int(row['ID']) for row in csv.DictReader(stream)]
    np.testing.assert_array_equal(np.load(str(node_order_path), allow_pickle=False), expected_order)

    upper = np.triu_indices(228, 1)
    statistics = {}
    matrices = {}
    for graph in manifest['graphs']:
        name = graph['name']
        arrays = {}
        for key in ('adjacency', 'supports_float32'):
            record = graph['arrays'][key]
            path = ROOT / record['path']
            assert file_hash(path) == record['file_sha256'], path
            arrays[key] = np.load(str(path), allow_pickle=False)
        adjacency = arrays['adjacency']
        supports = arrays['supports_float32']
        assert adjacency.shape == (228, 228) and adjacency.dtype == np.float64
        assert supports.shape == (228, 684) and supports.dtype == np.float32
        assert np.isfinite(adjacency).all() and np.isfinite(supports).all()
        assert (adjacency >= 0).all() and not np.any(np.diag(adjacency))
        np.testing.assert_array_equal(adjacency, adjacency.T)
        edges = np.count_nonzero(adjacency[upper])
        statistics[name] = {'edges': edges, 'density': edges / len(upper[0]),
                            'isolates': int(np.count_nonzero(~adjacency.any(axis=1)))}
        matrices[name] = arrays
    assert set(matrices) == {'original', 'no_edges', 'random_matched'}

    original = matrices['original']['adjacency']
    control = matrices['no_edges']['adjacency']
    random = matrices['random_matched']['adjacency']
    assert not np.any(control)
    np.testing.assert_array_equal(original, baseline_graph['adjacency'])
    support_difference = float(np.max(np.abs(matrices['original']['supports_float32'] -
                                            baseline_graph['supports'])))
    assert support_difference <= 2e-7  # Approximately two float32 epsilons at unit scale.

    identity = np.eye(228, dtype=np.float32)
    empty_supports = matrices['no_edges']['supports_float32']
    np.testing.assert_array_equal(empty_supports, np.concatenate([identity, -identity, identity], axis=1))
    original_weights = original[upper][original[upper] > 0]
    assert len(original_weights) == 832
    random_seed = next(graph['generation_seed'] for graph in manifest['graphs']
                       if graph['name'] == 'random_matched')
    assert random_seed == 314159
    rng = np.random.RandomState(random_seed)
    selected = rng.choice(len(upper[0]), len(original_weights), replace=False)
    expected_random_upper = np.zeros(len(upper[0]))
    expected_random_upper[selected] = rng.permutation(original_weights)
    np.testing.assert_array_equal(random[upper], expected_random_upper)
    assert not np.array_equal(random, original)
    return statistics, support_difference, empty_supports


def main():
    gate = read_json(ROOT / 'step2/gate.json')
    accepted = {record['path']: record['sha256'] for check in gate['checks']
                if check['status'] == 'passed' for record in check['evidence']}
    checkpoint = BASELINE / 'output/models/STGCN-9150'
    checkpoint_files = sorted(checkpoint.parent.glob(checkpoint.name + '.*'))
    assert {path.suffix for path in checkpoint_files} == {'.meta', '.index', '.data-00000-of-00001'}
    paths = checkpoint_files + [BASELINE / name for name in ('equivalence-input.npz',
                                                             'original-graph.npz', 'variable-hashes.json')]
    verified = {}
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        verified[relative] = file_hash(path)
        assert verified[relative] == accepted[relative], relative

    with np.load(str(BASELINE / 'original-graph.npz'), allow_pickle=False) as baseline_graph:
        stats, support_difference, empty_supports = verify_graphs(baseline_graph)
        baseline_supports = baseline_graph['supports']

    graph = tf.Graph()
    with graph.as_default():
        saver = tf.train.import_meta_graph(str(checkpoint) + '.meta')
    options = tf.ConfigProto(device_count={'GPU': 0}, intra_op_parallelism_threads=2,
                             inter_op_parallelism_threads=2)
    with tf.Session(graph=graph, config=options) as session:
        saver.restore(session, str(checkpoint))
        variables = graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES)
        hashes = {var.name: hashlib.sha256(value.tobytes()).hexdigest()
                  for var, value in zip(variables, session.run(variables))}
        assert hashes == read_json(BASELINE / 'variable-hashes.json')
        trainable = graph.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES)
        parameters = sum(int(np.prod(var.shape.as_list())) for var in trainable)
        assert parameters == 333604
        kernel, = graph.get_collection('graph_kernel')
        prediction, = graph.get_collection('y_pred')
        np.testing.assert_array_equal(session.run(kernel), baseline_supports)
        loss = graph.get_tensor_by_name('L2Loss_2:0')

        with np.load(str(BASELINE / 'equivalence-input.npz'), allow_pickle=False) as probe:
            inputs = probe['input'].astype(np.float32)
            feed = {'data_input:0': inputs, 'keep_prob:0': 1.0}
            restored_prediction, restored_loss = session.run([prediction, loss], feed)
            prediction_difference = float(np.max(np.abs(restored_prediction - probe['prediction'])))
            loss_difference = abs(float(restored_loss) - float(probe['loss']))
            assert prediction_difference <= 1e-6 and loss_difference <= 1e-6

        # Feed this diagnostic kernel to both original gconv calls in the saved graph.
        # Change one sensor's history only and keep weights, labels and LayerNorm fixed.
        feed[kernel] = empty_supports
        reference = session.run(prediction, feed)
        modified = inputs.copy()
        modified[:, :12, 0, :] += 1.0
        feed['data_input:0'] = modified
        difference = np.abs(session.run(prediction, feed) - reference)
        assert np.isfinite(difference).all()
        other_sensor_difference = difference[:, 1:, :]
        assert float(other_sensor_difference.max()) > 1e-5

    result = {
        'scope': 'baseline restore and graph candidates; adapter equivalence not evaluated',
        'tensorflow': tf.__version__, 'numpy': np.__version__, 'device': 'CPU, 2 intra-/inter-op threads',
        'baseline_files_verified_against_step2_gate': verified,
        'restored_global_variables_hash_match': len(hashes), 'trainable_parameters': parameters,
        'restored_prediction_max_abs_difference': prediction_difference,
        'restored_loss': float(restored_loss), 'restored_loss_abs_difference': loss_difference,
        'candidate_original_supports_max_abs_difference': support_difference,
        'graph_statistics': stats, 'random_graph_regeneration_exact': True,
        'no_edges_supports_exactly_I_negative_I_I': True,
        'baseline_model_diagnostic': {
            'specific_input': 'three first validation windows in the baseline equivalence archive',
            'intervention': '+1 normalized unit to all 12 history frames of sensor 0',
            'max_abs_prediction_change_other_sensors': float(other_sensor_difference.max()),
            'other_sensors_changing_above_1e-5': int(np.count_nonzero(
                np.any(other_sensor_difference > 1e-5, axis=(0, 2)))),
        },
    }
    report = json.dumps(result, indent=2) + '\n'
    (HERE / 'reference-audit.json').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
