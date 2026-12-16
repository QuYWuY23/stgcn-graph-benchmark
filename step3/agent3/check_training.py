"""Check one RMSProp update and a complete checkpoint round-trip per graph."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))  # embedded Python
from verify import BASELINE, GRAPH_ARTIFACTS, HERE, ROOT, read_json, session_config

import numpy as np
import tensorflow as tf

from graph_inputs import SPEED_CSV, load_pems_graph, read_array, read_graph_manifest
from models.trainer import build_training_graph
from utils.graph_tools import array_hash


def create_training_graph(adjacency, manifest):
    graph = tf.Graph()
    args = SimpleNamespace(**manifest['execution_config'])
    with graph.as_default():
        tf.set_random_seed(manifest['seed'])
        train = build_training_graph(adjacency, manifest['blocks'], args, manifest['window_counts']['train'])
        variables = tf.global_variables()
        trainable_count = len(tf.trainable_variables())
        initialize = tf.global_variables_initializer()
        saver = tf.train.Saver()
    return graph, train, variables, trainable_count, initialize, saver


def fingerprint(sess, variables):
    return {v.name: array_hash(value) for v, value in zip(variables, sess.run(variables))}


def smoke(name, graph_input, manifest, training_window, directory):
    adjacency = graph_input.adjacency
    graph, train, variables, count, initialize, saver = create_training_graph(adjacency, manifest)
    assert count == 25 and len(variables) == 76
    assert all(grad is not None for grad in train.gradients)
    feed = {'data_input:0': training_window, 'keep_prob:0': 1.0}
    with tf.Session(graph=graph, config=session_config()) as sess:
        sess.run(initialize)
        assert sess.run(train.global_steps) == 0
        before = fingerprint(sess, variables[:count])
        initial_loss = float(sess.run(train.loss, feed))
        _, grads = sess.run([train.train_op, train.gradients], feed)
        assert all(np.isfinite(value).all() for value in grads)
        final_loss, expected_prediction = sess.run([train.loss, train.prediction], feed)
        assert np.isfinite(initial_loss) and np.isfinite(final_loss) and np.isfinite(expected_prediction).all()
        assert sess.run(train.global_steps) == 1
        updated = fingerprint(sess, variables[:count])
        changed = [key for key in before if before[key] != updated[key]]
        assert changed
        expected_variables = fingerprint(sess, variables)
        expected_supports = sess.run(graph.get_tensor_by_name('chebyshev_supports:0'))
        checkpoint = saver.save(sess, str(directory / name), write_meta_graph=True)
        sess.run(train.train_op, feed)
        continued_variables = fingerprint(sess, variables)

    fresh, restored, fresh_vars, _, _, fresh_saver = create_training_graph(adjacency, manifest)
    with tf.Session(graph=fresh, config=session_config()) as sess:
        fresh_saver.restore(sess, checkpoint)
        assert fingerprint(sess, fresh_vars) == expected_variables
        restored_loss, restored_prediction = sess.run([restored.loss, restored.prediction], feed)
        assert restored_loss == final_loss and np.array_equal(restored_prediction, expected_prediction)
        assert sess.run(restored.global_steps) == 1
        sess.run(restored.train_op, feed)
        assert sess.run(restored.global_steps) == 2
        assert fingerprint(sess, fresh_vars) == continued_variables

    exported = tf.Graph()
    with exported.as_default():
        exported_saver = tf.train.import_meta_graph(checkpoint + '.meta', clear_devices=True)
    with tf.Session(graph=exported, config=session_config()) as sess:
        exported_saver.restore(sess, checkpoint)
        prediction, = exported.get_collection('y_pred')
        saved_prediction, saved_supports = sess.run(
            [prediction, exported.get_tensor_by_name('chebyshev_supports:0')], feed
        )
    assert np.array_equal(saved_supports, expected_supports)
    assert np.array_equal(saved_prediction, expected_prediction)
    print('One optimizer update and checkpoint round-trip: ' + name, flush=True)
    return {'graph': name, 'adjacency_sha256': graph_input.adjacency_sha256,
            'kernel_sha256': array_hash(expected_supports), 'trainable_tensors': count,
            'changed_trainable_tensors': len(changed), 'restored_global_variables': len(variables),
            'gradient_tensors_finite': len(grads), 'training_loss_before': initial_loss,
            'training_loss_after': float(final_loss), 'restored_loss': float(restored_loss),
            'restored_prediction_max_abs_difference': 0.0, 'restored_global_step': 1,
            'resumed_global_step': 2, 'resumed_update_matches_uninterrupted': True,
            'imported_meta_graph_supports_and_predictions_equal': True}, before


def main():
    manifest = read_json(BASELINE / 'manifest.json')
    fixture = read_json(GRAPH_ARTIFACTS / 'equivalence_inputs.json')
    assert fixture['windows'][0]['split'] == 'train'
    windows = read_array(GRAPH_ARTIFACTS / 'equivalence_windows.npy', fixture)
    sample = windows[:1, :fixture['n_his'] + 1]
    names = [entry['name'] for entry in read_graph_manifest(ROOT)['graphs']]
    with tempfile.TemporaryDirectory(dir=str(HERE), prefix='smoke-') as temporary:
        checks = [smoke(name, load_pems_graph(ROOT, name, ROOT / SPEED_CSV), manifest,
                        sample, Path(temporary)) for name in names]
    results, initial_weights = zip(*checks)
    assert all(weights == initial_weights[0] for weights in initial_weights)
    result = {'status': 'integration_smoke_passed', 'training_window_count': 1,
              'uses_validation_or_test': False, 'initial_weights_identical_across_graphs': True,
              'results': results}
    output = HERE / 'training-smoke.json'
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
