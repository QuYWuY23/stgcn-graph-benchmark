"""Measure per-sensor LayerNorm with fixed baseline weights on validation only."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'step3/agent1'))

from audit_adapter import BASELINE, check_weights, open_model, read_json, source_hashes
from data_loader.data_utils import data_gen
from graph_inputs import SPEED_CSV
from models.tester import multi_pred
from utils.math_utils import evaluation


def main():
    reference = read_json(BASELINE / 'reference-config.json')
    baseline = read_json(BASELINE / 'result.json')
    checkpoint = ROOT / baseline['checkpoint']
    config = reference['cli']
    data = reference['data']
    split = data_gen(str(ROOT / SPEED_CSV), tuple(data['days_train_val_test']),
                     config['n_route'], data['window_length'], data['day_slot'])
    windows = split.get_data('val')
    assert len(windows) == data['window_counts_derived'][1]
    steps = np.array(reference['evaluation']['horizons_steps']) - 1
    truth = windows[:, config['n_his'] + steps]
    options = tf.ConfigProto(device_count={'GPU': 0}, intra_op_parallelism_threads=2,
                             inter_op_parallelism_threads=2)
    hashes = source_hashes()
    author_moments = tf.nn.moments

    def channel_moments(x, axes, **kwargs):
        assert axes == [2, 3]
        return author_moments(x, axes=[3], **kwargs)

    with patch.object(tf.nn, 'moments', side_effect=channel_moments) as patched:
        session, _, (prediction, _, _) = open_model(checkpoint, options, 'original')
    assert patched.call_count == 3
    with session:
        weight_count = check_weights(session)
        adapted, count = multi_pred(session, prediction, windows, config['batch_size'],
                                     config['n_his'], config['n_pred'], steps)
    assert count == len(windows)

    with patch.object(tf.nn, 'moments', side_effect=channel_moments) as patched:
        session, _, (prediction, _, _) = open_model(checkpoint, options, 'no_edges')
    assert patched.call_count == 3
    with session:
        assert check_weights(session) == weight_count
        sample = windows[:3, :config['n_his'] + 1].copy()
        changed = sample.copy()
        changed[:, :config['n_his'], 0, :] += 1
        feed = {'data_input:0': sample, 'keep_prob:0': 1.0}
        before = session.run(prediction, feed_dict=feed)
        feed['data_input:0'] = changed
        after = session.run(prediction, feed_dict=feed)
    np.testing.assert_array_equal(before[:, 1:], after[:, 1:])
    own_delta = float(np.max(np.abs(after[:, 0] - before[:, 0])))
    assert own_delta > 0 and source_hashes() == hashes

    measured = evaluation(truth, adapted, split.get_stats()).reshape(-1, 3)
    assert np.isfinite(measured).all()
    measured[:, 0] *= 100
    metrics = ('MAPE_percent', 'MAE', 'RMSE')
    report = {
        'scope': 'validation only; no retraining; step2 weights; temporary change to LayerNorm reduction axes',
        'checkpoint': baseline['checkpoint'],
        'checkpoint_variables_matched': weight_count,
        'validation_windows': count,
        'source_sha256': hashes,
        'metrics_with_original_graph': [
            {'horizon_minutes': row['horizon_minutes'],
             'author_layer_norm': {key: row[key] for key in metrics},
             'per_sensor_layer_norm': dict(zip(metrics, new))}
            for row, new in zip(baseline['metrics']['val'], measured)
        ],
        'no_edges_with_per_sensor_layer_norm': {
            'intervention': '+1 on all history frames of sensor 0 in three validation windows',
            'own_prediction_max_abs_change': own_delta,
            'other_predictions_max_abs_change': float(np.max(np.abs(after[:, 1:] - before[:, 1:]))),
        },
    }
    (HERE / 'layer-norm-probe.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
