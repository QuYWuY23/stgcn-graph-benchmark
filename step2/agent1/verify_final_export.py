"""Compare independently restored batch-1340 predictions to agent2's batch-50 export."""
import hashlib
import json
from pathlib import Path
import re
import sys
sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUN = ROOT / 'step2/agent2/baseline-seed2026'


def main():
    result = json.loads((RUN / 'result.json').read_text(encoding='utf-8-sig'))
    restored = json.loads((HERE / 'baseline-final-results.json').read_text(encoding='utf-8-sig'))
    review = json.loads((HERE / 'baseline-review.json').read_text(encoding='utf-8-sig'))
    assert review['full_result_present'] and all(review['checks'].values())
    assert restored['checkpoint'] == result['checkpoint']
    assert restored['data']['test_windows_evaluated'] == restored['data']['batch_size'] == 1340
    with np.load(str(HERE / 'baseline-final-predictions.npz'), allow_pickle=False) as independent, \
            np.load(str(RUN / 'test-predictions.npz'), allow_pickle=False) as exported:
        a, b = independent['prediction_normalized'], exported['prediction_normalized']
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(independent['truth_normalized'], exported['truth_normalized'], rtol=0, atol=1e-10)
        max_prediction_diff = float(np.max(np.abs(a - b)))
    keys = ['MAPE_fraction', 'MAE', 'RMSE']
    a = np.array([[row[k] for k in keys] for row in restored['metrics']])
    b = np.array([[row[k] for k in keys] for row in result['metrics']['test']])
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=2e-5)
    log_bytes = (RUN.parent / (RUN.name + '.log')).read_bytes()
    log = log_bytes.decode('utf-16' if log_bytes.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig')
    final_log = log.split('Training model finished!')[-1].split('Testing model finished!')[0]
    lines = re.findall(r'Time Step\s+(\d+): MAPE\s+(\d+\.\d+)%; MAE\s+(\d+\.\d+); RMSE\s+(\d+\.\d+)', final_log)
    assert [int(row[0]) for row in lines] == [3, 6, 9]
    logged = np.array([[float(row[1]), float(row[2]), float(row[3])] for row in lines])
    printed_scale = a.copy()
    printed_scale[:, 0] *= 100
    np.testing.assert_allclose(printed_scale, logged, rtol=0, atol=0.00051)
    files = [RUN / 'result.json', RUN / 'test-predictions.npz', RUN.parent / (RUN.name + '.log'),
             HERE / 'baseline-final-results.json', HERE / 'baseline-final-predictions.npz', HERE / 'baseline-review.json']
    output = {'status': 'passed', 'checkpoint': result['checkpoint'],
              'batch1340_vs_batch50_prediction_normalized_max_abs_diff': max_prediction_diff,
              'batch1340_vs_batch50_metric_max_abs_diff': float(np.max(np.abs(a - b))),
              'metrics_atol': 2e-5, 'metrics_rtol': 1e-6,
              'prediction_atol': 1e-4, 'prediction_rtol': 1e-5,
              'tolerance_reason': 'float32 kernels may change summation order with batch size; check predictions and aggregate metrics separately',
              'author_final_stdout_matches': True, 'stdout_atol_in_printed_units': 0.00051,
              'raw_truth_verified': True,
              'evidence': [{'path': p.relative_to(ROOT).as_posix(), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]}
    (HERE / 'final-export-verification.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
