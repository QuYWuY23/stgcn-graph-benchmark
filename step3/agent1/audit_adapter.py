"""Independently compare the adapter with the accepted baseline on train/val windows."""

import hashlib
import json
import sys
from types import SimpleNamespace

from audit_reference import BASELINE, GRAPHS, HERE, ROOT, file_hash, read_json
import numpy as np
import tensorflow as tf


SOURCE = ROOT / 'step3/agent3/source'
sys.path.insert(0, str(SOURCE))
from graph_inputs import load_pems_graph
from models.trainer import build_training_graph


def spatial_matmuls(kernel):
    operations = sorted((op for op in kernel.consumers()
                         if op.type == 'MatMul' and op.name.startswith('stn_block_')),
                        key=lambda op: op.name)
    assert len(operations) == 2, [op.name for op in kernel.consumers()]
    assert all(op.inputs[1] is kernel for op in operations)
    return [op.outputs[0] for op in operations]


def measure(session, output, windows):
    prediction, loss, spatial = output
    buffer = windows[:, :13].copy()
    feed = {'data_input:0': buffer, 'keep_prob:0': 1.0}
    first, one_step_loss, *aggregation = session.run([prediction, loss] + spatial, feed)
    forecasts = [first]
    for _ in range(8):
        buffer[:, :11] = buffer[:, 1:12].copy()
        buffer[:, 11] = forecasts[-1]
        forecasts.append(session.run(prediction, feed))
    return np.stack(forecasts), float(one_step_loss), aggregation


def check_equivalence(reference, adapted, windows):
    old, old_loss, old_spatial = reference
    new, new_loss, new_spatial = adapted
    for actual, expected in [(new, old)] + list(zip(new_spatial, old_spatial)):
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
    error = old[0].astype(np.float64) - windows[:, 12].astype(np.float64)
    delta = new[0].astype(np.float64) - old[0].astype(np.float64)
    old_reduction_error = abs(old_loss - 0.5 * np.square(error).sum())
    new_reduction_error = abs(new_loss - 0.5 * np.square(error + delta).sum())
    for scalar, reduction_error in [(old_loss, old_reduction_error), (new_loss, new_reduction_error)]:
        assert np.isfinite(scalar)
        assert reduction_error <= 1e-6 + 1e-5 * abs(scalar)
    loss_bound = np.abs(error * delta).sum() + 0.5 * np.square(delta).sum()
    loss_bound += old_reduction_error + new_reduction_error + 1e-12
    assert abs(new_loss - old_loss) <= loss_bound
    return {'batch_size': len(windows), 'reference_loss': old_loss, 'adapted_loss': new_loss,
            'loss_abs_difference': abs(new_loss - old_loss), 'loss_bound': float(loss_bound),
            'old_and_new_loss_vs_float64_abs_error': [float(old_reduction_error), float(new_reduction_error)],
            'forecast_max_abs_difference_by_step': np.abs(new - old).max(axis=(1, 2, 3)).tolist(),
            'spatial_matmul_max_abs_difference': [float(np.max(np.abs(a - b)))
                                                  for a, b in zip(new_spatial, old_spatial)]}


def open_model(checkpoint, options, variant=None):
    graph = tf.Graph()
    with graph.as_default():
        if variant is None:
            saver = tf.train.import_meta_graph(str(checkpoint) + '.meta')
            kernel, = graph.get_collection('graph_kernel')
            prediction, = graph.get_collection('y_pred')
            loss = graph.get_tensor_by_name('L2Loss_2:0')
        else:
            config = read_json(BASELINE / 'manifest.json')
            data_path = ROOT / 'data/PeMSD7-M/PeMSD7_V_228.csv'
            graph_input = load_pems_graph(ROOT, variant, data_path)
            model = build_training_graph(graph_input.adjacency, config['blocks'],
                                         SimpleNamespace(**config['execution_config']), 9112)
            assert not graph.get_collection('graph_kernel')
            kernel = graph.get_tensor_by_name('chebyshev_supports:0')
            prediction, loss = model.prediction, model.loss
            saver = tf.train.Saver()
        spatial = spatial_matmuls(kernel)
    session = tf.Session(graph=graph, config=options)
    saver.restore(session, str(checkpoint))
    return session, kernel, (prediction, loss, spatial)


def check_weights(session):
    variables = session.graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES)
    hashes = {var.name: hashlib.sha256(value.tobytes()).hexdigest()
              for var, value in zip(variables, session.run(variables))}
    assert hashes == read_json(BASELINE / 'variable-hashes.json')
    return len(hashes)


def check_control(session, spatial):
    differences = []
    for output in spatial:
        matmul_input = output.op.inputs[0]
        original = np.ones((2, 228), dtype=np.float32)
        changed = original.copy()
        changed[:, 0] += 1.0
        before = session.run(output, {matmul_input: original}).reshape(2, 3, 228)
        after = session.run(output, {matmul_input: changed}).reshape(2, 3, 228)
        delta = after - before
        np.testing.assert_array_equal(delta[:, :, 1:], 0.0)
        np.testing.assert_array_equal(delta[0, :, 0], [1., -1., 1.])
        differences.append(float(np.abs(delta[:, :, 1:]).max()))
    return differences


def source_hashes():
    return {path.relative_to(ROOT).as_posix(): file_hash(path) for path in sorted(SOURCE.rglob('*.py'))}


def main():
    hashes = source_hashes()
    reference_data = read_json(GRAPHS / 'equivalence_inputs.json')
    path = GRAPHS / 'equivalence_windows.npy'
    assert file_hash(path) == reference_data['file_sha256']
    assert {window['split'] for window in reference_data['windows']} == {'train', 'val'}
    windows = np.load(str(path), allow_pickle=False)
    checkpoint = BASELINE / 'output/models/STGCN-9150'
    options = tf.ConfigProto(device_count={'GPU': 0}, intra_op_parallelism_threads=2,
                             inter_op_parallelism_threads=2)
    batches = {row['name']: windows[row['start']:row['stop']] for row in reference_data['batches']}
    session, kernel, output = open_model(checkpoint, options)
    with session:
        baseline_supports = session.run(kernel)
        reference = {name: measure(session, output, batch) for name, batch in batches.items()}
        repeat = measure(session, output, batches['train_single'])
        repeat_diff = float(np.max(np.abs(reference['train_single'][0] - repeat[0])))
        assert repeat_diff == 0.0

    session, kernel, output = open_model(checkpoint, options, 'original')
    with session:
        weight_count = check_weights(session)
        original_supports = session.run(kernel)
        np.testing.assert_allclose(original_supports, baseline_supports, atol=2e-7, rtol=0.0)
        audit = {name: check_equivalence(reference[name], measure(session, output, batch), batch)
                 for name, batch in batches.items()}
        sample = batches['train_single']
        original_sample = measure(session, output, sample)

    session, kernel, output = open_model(checkpoint, options, 'random_matched')
    with session:
        check_weights(session)
        random_supports = session.run(kernel)
        assert not np.array_equal(original_supports, random_supports)
        random_aggregation = measure(session, output, sample)[2]
        spatial_changes = [float(np.max(np.abs(a - b)))
                           for a, b in zip(original_sample[2], random_aggregation)]
        assert min(spatial_changes) > 1e-5

    session, kernel, output = open_model(checkpoint, options, 'no_edges')
    with session:
        check_weights(session)
        np.testing.assert_array_equal(session.run(kernel), np.load(str(GRAPHS / 'no_edges_supports_float32.npy')))
        control_errors = check_control(session, output[2])

    session, kernel, output = open_model(checkpoint, options, 'original')
    with session:
        check_weights(session)
        np.testing.assert_array_equal(session.run(kernel), original_supports)
        restored_original = measure(session, output, sample)
        np.testing.assert_array_equal(restored_original[0], original_sample[0])
        assert restored_original[1] == original_sample[1]

    assert source_hashes() == hashes
    result = {'status': 'checked_adapter_at_recorded_source_hashes', 'source_sha256': hashes,
              'equivalence_windows_sha256': reference_data['file_sha256'], 'tensorflow': tf.__version__,
              'device': 'CPU, 2 intra-/inter-op threads', 'restored_global_variable_count': weight_count,
              'baseline_same_batch_repeat_max_abs_diff': repeat_diff,
              'baseline_vs_adapted_support_max_abs_diff': float(np.max(np.abs(original_supports - baseline_supports))),
              'prediction_and_spatial_tolerance': {'atol': 1e-6, 'rtol': 1e-5},
              'batches': audit, 'original_to_random_spatial_max_abs_changes': spatial_changes,
              'control_spatial_matmul_off_node_max_abs_changes': control_errors,
              'rebuild_with_original_matrices_predictions_and_loss_exact': True}
    (HERE / 'adapter-audit.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('Checked original -> random_matched -> no_edges -> original; report in adapter-audit.json')


if __name__ == '__main__':
    main()
