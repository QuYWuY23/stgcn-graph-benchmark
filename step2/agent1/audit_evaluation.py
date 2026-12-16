"""Audit original STGCN evaluation; restore weights without training or editing upstream.

Default checkpoint is smoke-only. A full checkpoint may be explicitly supplied for
later review; successful inference alone never certifies completed training.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / 'upstream/STGCN_IJCAI-18'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '2'
os.environ['TF_NUM_INTEROP_THREADS'] = '2'
sys.path.insert(0, str(SOURCE))
import numpy as np
import pandas as pd
import tensorflow as tf
from data_loader.data_utils import Dataset, seq_gen
from models.tester import multi_pred, model_inference
from utils.math_utils import evaluation, MAPE


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.resolve().relative_to(ROOT).as_posix()


def independent_metrics(truth, prediction, stats):
    """Input axes: truth [B,H,N,C], prediction [H,B,N,C]."""
    truth = np.moveaxis(truth, 1, 0) * stats['std'] + stats['mean']
    prediction = prediction.astype(np.float64) * stats['std'] + stats['mean']
    error = prediction - truth
    axes = (1, 2, 3)
    return np.stack([np.mean(np.abs(error) / (truth + 1e-5), axis=axes),
                     np.mean(np.abs(error), axis=axes),
                     np.sqrt(np.mean(error ** 2, axis=axes))], axis=1)


def fixtures():
    stats = {'mean': 47.0, 'std': 11.0}
    truth = np.arange(30, dtype=float).reshape(5, 3, 2, 1) / 30
    prediction = np.moveaxis(truth, 1, 0) + np.array([0.1, -0.3, 0.7])[:, None, None, None]
    reference = independent_metrics(truth, prediction, stats)
    np.testing.assert_allclose(evaluation(truth, prediction, stats).reshape(3, 3), reference,
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(reference[:, 1], [1.1, 3.3, 7.7], rtol=0, atol=1e-12)
    np.testing.assert_allclose(MAPE(np.array([0.0]), np.array([1.0])), 100000.0)
    # This diagnostic records the original signed denominator, including negatives.
    assert MAPE(np.array([-2.0]), np.array([-1.0])) < 0
    assert not np.isfinite(MAPE(np.array([np.nan]), np.array([1.0])))

    class IncrementSession:
        def __init__(self, list_output=False):
            self.batches = []
            self.list_output = list_output

        def run(self, op, feed_dict):
            assert feed_dict['keep_prob:0'] == 1.0
            self.batches.append(len(feed_dict['data_input:0']))
            pred = feed_dict['data_input:0'][:, 11] + 1
            return [pred] if self.list_output else pred

    sequence = np.tile(np.arange(21.0)[None, :, None, None], (5, 1, 2, 1))
    saved = sequence.copy()
    session = IncrementSession()
    steps = np.array([2, 5, 8])
    forecast, count = multi_pred(session, None, sequence, 3, 12, 9, steps)
    assert count == 5 and session.batches == [3] * 9 + [2] * 9
    np.testing.assert_array_equal(forecast[:, 0, 0, 0], [14, 17, 20])
    np.testing.assert_array_equal(sequence, saved)
    sequence[:, 12:] = 100000
    mutated, _ = multi_pred(IncrementSession(True), None, sequence, 3, 12, 9, steps)
    np.testing.assert_array_equal(mutated, forecast)

    class ConstantSession:
        def __init__(self, val, test):
            self.val, self.test, self.test_calls = val, test, 0

        def run(self, op, feed_dict):
            is_val = feed_dict['data_input:0'][0, 12, 0, 0] == 10
            if not is_val:
                self.test_calls += 1
            values = self.val if is_val else self.test
            return np.array(values).reshape(1, 2, 1)

    dataset = Dataset({'val': np.full((1, 21, 2, 1), 10.0),
                       'test': np.full((1, 21, 2, 1), 20.0)}, {'mean': 0.0, 'std': 1.0})
    initial = np.array([40., 100000., 100000.])
    minima, first_test = model_inference(ConstantSession([10., 6.], [19., 19.]), None,
                                         dataset, 1, 12, 9, np.array([2]), initial.copy(), initial.copy())
    first_minima = minima.copy()
    minima, second_test = model_inference(ConstantSession([7.9, 7.9], [15., 15.]), None,
                                          dataset, 1, 12, 9, np.array([2]), minima, first_test)
    assert minima[1] == first_minima[1] and minima[2] < first_minima[2]
    assert first_test[1] == 1 and second_test[1] == 5
    no_improvement = ConstantSession([0., 0.], [20., 20.])
    _, unchanged = model_inference(no_improvement, None, dataset, 1, 12, 9, np.array([2]), minima, second_test)
    assert no_improvement.test_calls == 0
    np.testing.assert_array_equal(unchanged, second_test)
    return {'passed': True, 'independent_metric_fixture': reference.tolist(),
            'zero_truth_mape_fraction': 100000., 'negative_denominator_preserved': True,
            'nan_not_masked': True, 'rollout_steps': [3, 6, 9], 'target_indices': [14, 17, 20],
            'future_truth_ignored_in_rollout': True, 'source_sequence_unchanged': True,
            'dynamic_tail_preserved': True, 'list_and_tensor_outputs_equal': True,
            'validation_minima_can_mix_epochs': True,
            'test_not_consulted_without_validation_improvement': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='step1/agent2/smoke-final/output/models/STGCN-2')
    parser.add_argument('--test-count', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=50)
    parser.add_argument('--output-prefix', default='audit')
    args = parser.parse_args()
    if not args.output_prefix.replace('-', '').replace('_', '').isalnum():
        raise ValueError('Use a simple output-prefix inside step2/agent1')
    checkpoint = (ROOT / args.checkpoint).resolve()
    relative(checkpoint)
    if not 1 <= args.test_count <= 1340 or args.batch_size < 1:
        raise ValueError('test-count must be in [1,1340]; batch-size must be positive')
    commit = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD']).decode().strip()
    config = json.loads((ROOT / 'step1/agent1/first-run-config.json').read_text(encoding='utf-8-sig'))
    assert commit == config['upstream_commit']
    assert not subprocess.check_output(['git', '-C', str(SOURCE), 'diff', '--name-only']).strip()
    evidence = []
    manifest = json.loads((ROOT / 'step1/agent2/source-files.json').read_text(encoding='utf-8-sig'))
    data_manifest = json.loads((ROOT / 'step1/agent2/data-manifest.json').read_text(encoding='utf-8-sig'))
    records = [x for x in manifest['files'] if x['path'].endswith('.py')] + data_manifest['files']
    for record in records:
        path = ROOT / record['path']
        assert digest(path) == record['sha256'], record['path']
        evidence.append({'path': record['path'], 'sha256': digest(path)})
    result = {'status': 'evaluation_audited_training_completion_not_certified',
              'checked_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'commit': commit, 'numpy': np.__version__, 'tensorflow': tf.__version__,
              'fixtures': fixtures(), 'verified_inputs': evidence}

    raw = pd.read_csv(str(ROOT / 'data/PeMSD7-M/PeMSD7_V_228.csv'), header=None).values
    assert raw.shape == (12672, 228) and np.isfinite(raw).all() and raw.min() > 0
    # Count each raw train row exactly as often as in overlapping train windows.
    multiplicity = np.convolve(np.ones(268), np.ones(21))
    weights = np.tile(multiplicity, 34)[:, None]
    train = raw[:9792]
    total = weights.sum() * 228
    mean = float((train * weights).sum() / total)
    std = float(np.sqrt(((train - mean) ** 2 * weights).sum() / total))
    stats = {'mean': mean, 'std': std}
    smoke = json.loads((ROOT / 'step1/agent2/smoke-final/result.json').read_text(encoding='utf-8-sig'))
    np.testing.assert_allclose([mean, std], [smoke['normalization']['mean'], smoke['normalization']['std']],
                               rtol=0, atol=1e-10)
    sequence = seq_gen(5, raw, 39, 21, 228, 288)[:args.test_count]
    sequence = (sequence - mean) / std
    steps = np.array([2, 5, 8])
    result['normalization'] = stats
    result['data'] = {'split_days': [34, 5, 5], 'full_window_counts': [9112, 1340, 1340],
                      'raw_min': float(raw.min()), 'raw_max': float(raw.max()),
                      'test_windows_evaluated': args.test_count, 'batch_size': args.batch_size,
                      'units': 'original CSV speed units; physical unit not independently confirmed'}
    graph = tf.Graph()
    with graph.as_default():
        saver = tf.train.import_meta_graph(str(checkpoint) + '.meta')
    with tf.Session(graph=graph) as session:
        saver.restore(session, str(checkpoint))
        pred = graph.get_collection('y_pred')[0]
        assert graph.get_tensor_by_name('data_input:0').shape.as_list() == [None, 13, 228, 1]
        parameters = int(sum(np.prod(v.shape.as_list()) for v in graph.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES)))
        assert parameters == 333604
        probe = sequence[:3, :13].copy()
        expected = session.run(pred, {'data_input:0': probe, 'keep_prob:0': 1.0})
        probe[:, 12] = 100000
        mutated = session.run(pred, {'data_input:0': probe, 'keep_prob:0': 1.0})
        np.testing.assert_array_equal(expected, mutated)
        prediction, count = multi_pred(session, pred, sequence, args.batch_size, 12, 9, steps)
    assert count == args.test_count and np.isfinite(prediction).all()
    truth = sequence[:, steps + 12]
    original = evaluation(truth, prediction, stats).reshape(3, 3)
    independent = independent_metrics(truth, prediction, stats)
    np.testing.assert_allclose(original, independent, rtol=1e-6, atol=2e-5)
    is_smoke = relative(checkpoint) == smoke['checkpoint']
    if is_smoke and args.test_count == 50:
        reported = np.array([[r['MAPE_fraction'], r['MAE'], r['RMSE']] for r in smoke['metrics_subset_only']])
        np.testing.assert_allclose(original, reported, rtol=1e-6, atol=2e-5)
    result['checkpoint'] = relative(checkpoint)
    result['checkpoint_kind'] = 'smoke_only_two_optimizer_steps' if is_smoke else 'explicit_checkpoint_training_log_review_required'
    result['parameters'] = parameters
    result['actual_model_future_target_mutation_max_abs_diff'] = float(np.max(np.abs(expected - mutated)))
    result['independent_metrics_max_abs_diff'] = float(np.max(np.abs(original - independent)))
    result['metric_tolerance'] = {'atol': 2e-5, 'rtol': 1e-6,
        'reason': 'original inverse transform of predictions uses float32; independent calculation uses float64'}
    result['metrics'] = [dict(horizon_minutes=h, MAPE_fraction=float(row[0]),
                               MAPE_percent=float(100 * row[0]), MAE=float(row[1]), RMSE=float(row[2]))
                         for h, row in zip([15, 30, 45], original)]
    result['checkpoint_files'] = [{'path': relative(p), 'sha256': digest(p)}
                                  for p in sorted(checkpoint.parent.glob(checkpoint.name + '.*'))]
    result['agent2_step2_files_at_check'] = [relative(p) for p in sorted((ROOT / 'step2/agent2').rglob('*')) if p.is_file()]
    result['limitations'] = ['Inference does not certify full training or checkpoint selection.',
                             'Smoke values must not be used in the paper comparison.',
                             'Physical units and published masking/selection details remain unconfirmed.']
    np.savez_compressed(str(HERE / (args.output_prefix + '-predictions.npz')),
                        truth_normalized=truth, prediction_normalized=prediction,
                        mean=mean, std=std, horizon_minutes=np.array([15, 30, 45]))
    (HERE / (args.output_prefix + '-results.json')).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ['status', 'checkpoint_kind', 'parameters',
          'independent_metrics_max_abs_diff', 'metrics', 'agent2_step2_files_at_check']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
