"""Compare the fixed step2 test export with the external-graph model."""

import json
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'step3/agent1'))

from audit_adapter import BASELINE, check_weights, file_hash, open_model, read_json, source_hashes
from data_loader.data_utils import data_gen
from graph_inputs import SPEED_CSV
from models.tester import multi_pred
from utils.math_utils import evaluation


def main():
    reference = read_json(BASELINE / 'reference-config.json')
    baseline = read_json(BASELINE / 'result.json')
    export = BASELINE / 'test-predictions.npz'
    gate = read_json(ROOT / 'step2/gate.json')
    accepted = {item['path']: item['sha256'] for check in gate['checks']
                if check['status'] == 'passed' for item in check['evidence']}
    for path in (export, BASELINE / 'result.json', BASELINE / 'reference-config.json'):
        assert file_hash(path) == accepted[path.relative_to(ROOT).as_posix()], path

    config = reference['cli']
    data = reference['data']
    split = data_gen(str(ROOT / SPEED_CSV), tuple(data['days_train_val_test']),
                     config['n_route'], data['window_length'], data['day_slot'])
    windows = split.get_data('test')
    stats = split.get_stats()
    steps = np.array(reference['evaluation']['horizons_steps']) - 1
    truth = windows[:, config['n_his'] + steps]
    options = tf.ConfigProto(device_count={'GPU': 0}, intra_op_parallelism_threads=2,
                             inter_op_parallelism_threads=2)
    hashes = source_hashes()
    session, _, (prediction, _, _) = open_model(ROOT / baseline['checkpoint'], options, 'original')
    with session:
        weight_count = check_weights(session)
        predicted, count = multi_pred(session, prediction, windows, config['batch_size'],
                                      config['n_his'], config['n_pred'], steps)
    assert count == data['window_counts_derived'][2]
    assert source_hashes() == hashes

    with np.load(str(export), allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored['steps'], steps)
        np.testing.assert_array_equal(stored['truth_normalized'], truth)
        np.testing.assert_array_equal([stored['mean'], stored['std']],
                                      [stats['mean'], stats['std']])
        expected = stored['prediction_normalized']
        np.testing.assert_allclose(predicted, expected, atol=1e-6, rtol=1e-5, equal_nan=False)
        prediction_delta = float(np.max(np.abs(predicted - expected)))

    measured = evaluation(truth, predicted, stats).reshape(-1, 3)
    measured[:, 0] *= 100
    metrics = ('MAPE_percent', 'MAE', 'RMSE')
    recorded = np.array([[row[key] for key in metrics] for row in baseline['metrics']['test']])
    np.testing.assert_allclose(measured, recorded, atol=2e-5, rtol=1e-6, equal_nan=False)
    report = {
        'scope': 'fixed original adjacency and author LayerNorm; inference only; no selection or tuning',
        'status': 'passed',
        'dataset': 'PeMSD7(M)',
        'checkpoint': baseline['checkpoint'],
        'checkpoint_variables_matched': weight_count,
        'test_windows': count,
        'batch_size': config['batch_size'],
        'source_sha256': hashes,
        'baseline_test_export_sha256': file_hash(export),
        'prediction_normalized_max_abs_difference': prediction_delta,
        'metric_max_abs_difference': float(np.max(np.abs(measured - recorded))),
        'metrics': [
            {'horizon_minutes': horizon, 'step2': dict(zip(metrics, old)),
             'external_graph': dict(zip(metrics, new))}
            for horizon, old, new in zip(reference['evaluation']['horizons_minutes'], recorded, measured)
        ],
    }
    (HERE / 'metrics-verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
