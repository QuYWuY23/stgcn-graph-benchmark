"""Review agent2's saved baseline evidence; never train or change run files."""
import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
import numpy as np
import pandas as pd


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='step2/agent2/baseline-seed2026')
    args = parser.parse_args()
    run = (ROOT / args.run).resolve()
    run.relative_to(ROOT)
    config = read(ROOT / 'step1/agent1/first-run-config.json')
    checks = {}
    evidence = []

    def pin(path):
        evidence.append({'path': path.relative_to(ROOT).as_posix(), 'sha256': sha(path)})

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise ValueError('Baseline review failed: ' + name)

    pin(ROOT / 'step1/gate.json')
    pin(ROOT / 'step1/agent1/first-run-config.json')
    manifest = read(run / 'manifest.json')
    pin(run / 'manifest.json')
    check('step1_fingerprint', manifest['upstream_step1_fingerprint'] == sha(ROOT / 'step1/gate.json'))
    check('configuration', manifest['execution_config'] == config['cli'])
    check('architecture', manifest['blocks'] == config['architecture']['blocks_argument'])
    check('commit', manifest['upstream_commit'] == config['upstream_commit'])
    check('full_windows', manifest['window_counts'] == {'train': 9112, 'val': 1340, 'test': 1340})
    check('seed_recorded', isinstance(manifest['seed'], int) and bool(manifest['seed_method']))
    check('checkpoint_rule', manifest['checkpoint_rule'] == 'author latest checkpoint after epoch 50; not validation-best')
    for filename, key in [('execution-driver.py', 'driver_sha256'),
                          ('reference-config.json', 'reference_config_sha256'),
                          ('requirements-lock.txt', 'dependency_lock_sha256')]:
        check(filename + '_hash', sha(run / filename) == manifest[key])
        pin(run / filename)
    check('reference_config_identity', sha(run / 'reference-config.json') == sha(ROOT / 'step1/agent1/first-run-config.json'))
    sources = read(run / 'source-manifest.json')
    original = read(ROOT / 'step1/agent2/source-files.json')
    expected = {Path(x['path']).relative_to('upstream/STGCN_IJCAI-18').as_posix(): x['sha256']
                for x in original['files']}
    for record in sources['files']:
        path = ROOT / record['path']
        suffix = path.relative_to(run / 'source').as_posix()
        check('source_' + suffix, sha(path) == record['sha256'] == expected[suffix])
        pin(path)
    source_suffixes = {str((ROOT / x['path']).relative_to(run / 'source')).replace('\\', '/') for x in sources['files']}
    check('all_python_sources_pinned', {x for x in expected if x.endswith('.py')} <= source_suffixes)
    pin(run / 'source-manifest.json')
    check('data_manifest_identity', manifest['data_manifest'] == read(ROOT / 'step1/agent2/data-manifest.json'))
    for record in manifest['data_manifest']['files']:
        check('data_' + record['path'], sha(ROOT / record['path']) == record['sha256'])
    normalization = read(HERE / 'audit-results.json')['normalization']
    np.testing.assert_allclose([manifest['normalization'][k] for k in ['mean', 'std']],
                               [normalization[k] for k in ['mean', 'std']], rtol=0, atol=1e-10)
    check('train_normalization', True)
    result = None
    status = 'configuration_verified_waiting_for_full_training'
    if (run / 'result.json').exists():
        result = read(run / 'result.json')
        check('complete_status', result['status'] == 'completed_full_repository_baseline' and manifest['status'] == 'completed')
        check('full_training_steps', result['completed_epochs'] == 50 and result['global_step'] == 9150)
        epochs = [json.loads(x) for x in (run / 'epochs.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
        saves = [json.loads(x) for x in (run / 'saves.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
        check('fifty_epoch_records', [r['epoch'] for r in epochs] == list(range(1, 51)))
        check('five_saves', [r['step'] for r in saves] == [1830, 3660, 5490, 7320, 9150])
        log = run.parent / (run.name + '.log')
        # PowerShell 5 redirection can produce UTF-16; PowerShell 7 uses UTF-8.
        log_bytes = log.read_bytes()
        log_text = log_bytes.decode('utf-16' if log_bytes.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')
        check('fifty_logged_train_epochs', [int(x) for x in re.findall(r'Epoch\s+(\d+) Training Time', log_text)] == list(range(50)))
        check('author_test_finished', 'Training model finished!' in log_text and 'Testing model finished!' in log_text)
        checkpoint = ROOT / result['checkpoint']
        check('final_checkpoint', checkpoint.resolve() == (run / 'output/models/STGCN-9150').resolve())
        pointer = (checkpoint.parent / 'checkpoint').read_text(encoding='utf-8')
        check('latest_checkpoint_pointer', 'STGCN-9150' in pointer.splitlines()[0])
        for extension in ['.meta', '.index', '.data-00000-of-00001']:
            check('checkpoint' + extension, Path(str(checkpoint) + extension).stat().st_size > 0)
            pin(Path(str(checkpoint) + extension))
        max_diff = 0.0
        raw = pd.read_csv(str(ROOT / 'data/PeMSD7-M/PeMSD7_V_228.csv'), header=None).values
        for split in ['val', 'test']:
            with np.load(str(run / (split + '-predictions.npz')), allow_pickle=False) as archive:
                truth = archive['truth_normalized']
                prediction = archive['prediction_normalized']
                check(split + '_shapes', truth.shape == (1340, 3, 228, 1) and prediction.shape == (3, 1340, 228, 1))
                check(split + '_horizons', np.array_equal(archive['steps'], [2, 5, 8]))
                np.testing.assert_allclose([float(archive['mean']), float(archive['std'])],
                                           [normalization['mean'], normalization['std']], rtol=0, atol=1e-10)
                check(split + '_finite', np.isfinite(truth).all() and np.isfinite(prediction).all())
                offset_days = 34 if split == 'val' else 39
                starts = np.repeat((np.arange(5) + offset_days) * 288, 268) + np.tile(np.arange(268), 5)
                # Reconstruct exact truth independently of the exported NPZ.
                expected_truth = raw[starts[:, None] + np.array([14, 17, 20])[None, :], :, None]
                expected_truth = (expected_truth - normalization['mean']) / normalization['std']
                np.testing.assert_allclose(truth, expected_truth, rtol=0, atol=1e-10)
                check(split + '_truth_matches_raw_horizons_and_order', True)
                physical_truth = np.moveaxis(truth, 1, 0) * float(archive['std']) + float(archive['mean'])
                physical_prediction = prediction.astype(float) * float(archive['std']) + float(archive['mean'])
                error = physical_prediction - physical_truth
                calculated = np.stack([np.mean(np.abs(error) / (physical_truth + 1e-5), axis=(1, 2, 3)),
                                       np.mean(np.abs(error), axis=(1, 2, 3)),
                                       np.sqrt(np.mean(error ** 2, axis=(1, 2, 3)))], axis=1)
            rows = result['metrics'][split]
            check(split + '_metric_horizons', [r['horizon_minutes'] for r in rows] == [15, 30, 45])
            reported = np.array([[r['MAPE_fraction'], r['MAE'], r['RMSE']] for r in rows])
            np.testing.assert_allclose(calculated, reported, rtol=1e-6, atol=2e-5)
            np.testing.assert_allclose([r['MAPE_percent'] for r in rows], reported[:, 0] * 100, rtol=0, atol=1e-12)
            max_diff = max(max_diff, float(np.max(np.abs(calculated - reported))))
            pin(run / (split + '-predictions.npz'))
        check('parameter_count', result['parameters'] == 333604)
        check('restore_report', result['restore']['all_global_variable_hashes_equal'] and
              result['restore']['prediction_max_abs_difference'] <= 1e-6)
        for filename in ['result.json', 'epochs.jsonl', 'saves.jsonl', 'output/models/checkpoint']:
            pin(run / filename)
        pin(log)
        status = 'saved_full_baseline_metrics_verified_coordinator_review_required'
    with (ROOT / 'step1/agent1/published-metrics.csv').open(encoding='utf-8-sig', newline='') as stream:
        published = list(csv.DictReader(stream))
    pin(ROOT / 'step1/agent1/published-metrics.csv')
    fields = ['horizon_minutes', 'paper_MAE', 'paper_RMSE', 'paper_MAPE_percent',
              'run_MAE', 'run_RMSE', 'run_MAPE_percent', 'delta_MAE', 'delta_RMSE', 'delta_MAPE_pp',
              'status', 'comparability', 'checkpoint']
    with (HERE / 'comparison.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for paper in published:
            row = {'horizon_minutes': paper['horizon_minutes'], 'paper_MAE': paper['MAE'],
                   'paper_RMSE': paper['RMSE'], 'paper_MAPE_percent': paper['MAPE_percent'],
                   'status': 'measured_full_baseline' if result else 'pending_full_baseline',
                   'comparability': 'repository_configuration_differs; physical_units_unconfirmed; published_mask_and_selection_unspecified'}
            if result:
                measured = next(x for x in result['metrics']['test'] if x['horizon_minutes'] == int(paper['horizon_minutes']))
                for metric in ['MAE', 'RMSE', 'MAPE_percent']:
                    row['run_' + metric] = measured[metric]
                # Do not calculate deltas until physical units and metric
                # definitions of the published run are confirmed compatible.
                row.update(checkpoint=result['checkpoint'])
            writer.writerow(row)
    output = {'status': status, 'checked_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'run': run.relative_to(ROOT).as_posix(), 'manifest_status': manifest['status'],
              'checks': checks, 'evidence': evidence,
              'full_result_present': result is not None,
              'independent_metrics_max_abs_diff': max_diff if result else None,
              'comparison_delta_interpretation': 'Deltas left empty: physical units and published metric/selection compatibility are unconfirmed.',
              'remaining': [] if result else ['Complete 50 epochs and review saved final checkpoint, full test predictions, and training log.']}
    (HERE / 'baseline-review.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: output[k] for k in ['status', 'manifest_status', 'full_result_present', 'remaining']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
