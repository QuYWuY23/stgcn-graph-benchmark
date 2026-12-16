"""Coordinator review: read agent artifacts; write only coordinator evidence.

No training or modifications to agent-owned results, code or data.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / 'upstream/STGCN_IJCAI-18'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '2'
os.environ['TF_NUM_INTEROP_THREADS'] = '2'
sys.dont_write_bytecode = True
sys.path.insert(0, str(SOURCE))


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', str(SOURCE)] + list(args))


def main():
    import numpy as np
    import pandas as pd
    import scipy
    import tensorflow as tf
    from data_loader.data_utils import seq_gen
    from utils.math_graph import weight_matrix, scaled_laplacian, cheb_poly_approx
    from models.tester import multi_pred
    from utils.math_utils import evaluation

    commit = '4ab75ab69af354d6a0ab86aefa082d389b187127'
    assert git('rev-parse', 'HEAD').decode().strip() == commit
    assert not git('status', '--porcelain', '--untracked-files=no').strip()
    records = []
    for path in ['step1/agent1/evidence-hashes.json', 'step1/agent2/evidence-hashes.json']:
        entries = read(path)
        if isinstance(entries, dict):
            entries = entries['files']
        assert isinstance(entries, list)
        for entry in entries:
            assert sha(ROOT / entry['path']) == entry['sha256'], entry['path']
        records.append({'manifest': path, 'verified_files': len(entries)})
    for path in ['step1/agent2/source-files.json', 'step1/agent2/data-manifest.json']:
        entries = read(path)['files']
        for entry in entries:
            assert sha(ROOT / entry['path']) == entry['sha256'], entry['path']
        records.append({'manifest': path, 'verified_files': len(entries)})

    lock = read('step1/agent1/source-lock.json')
    for entry in lock['source_files']:
        original = git('show', commit + ':' + entry['upstream_path'])
        snapshot = (ROOT / entry['path']).read_bytes()
        current = (SOURCE / entry['upstream_path']).read_bytes()
        assert hashlib.sha256(snapshot).hexdigest() == entry['sha256']
        assert original == snapshot
        assert current.replace(b'\r\n', b'\n') == original.replace(b'\r\n', b'\n')
    assert sha(ROOT / lock['paper']['path']) == lock['paper']['sha256']
    for entry in read('step1/agent3/source-manifest.json')['files']:
        blob = (ROOT / 'step1/agent3' / entry['path']).read_bytes()
        blob_hash = hashlib.sha1(b'blob ' + str(len(blob)).encode() + b'\0' + blob).hexdigest()
        assert blob_hash == entry['git_blob_sha1']
        assert blob == git('show', commit + ':' + entry['upstream_path'])

    pip_check = subprocess.check_output([sys.executable, '-X', 'utf8', '-m', 'pip', 'check']).decode()
    frozen = subprocess.check_output([sys.executable, '-X', 'utf8', '-m', 'pip', 'freeze', '--all']).decode()
    expected = (ROOT / 'step1/agent2/requirements-lock.txt').read_text(encoding='utf-8-sig')
    assert set(frozen.splitlines()) == set(expected.splitlines())
    assert [tf.__version__, np.__version__, scipy.__version__, pd.__version__] == ['1.15.0', '1.18.5', '1.4.1', '1.0.5']
    with zipfile.ZipFile(str(SOURCE / 'dataset/PeMSD7_Full.zip')) as archive:
        for name in ['PeMSD7_V_228.csv', 'PeMSD7_W_228.csv']:
            assert archive.read(name) == (ROOT / 'data/PeMSD7-M' / name).read_bytes()

    v = pd.read_csv(ROOT / 'data/PeMSD7-M/PeMSD7_V_228.csv', header=None).values
    d = pd.read_csv(ROOT / 'data/PeMSD7-M/PeMSD7_W_228.csv', header=None).values
    assert v.shape == (12672, 228) and d.shape == (228, 228)
    assert np.isfinite(v).all() and (v > 0).all() and np.isfinite(d).all() and (d >= 0).all()
    np.testing.assert_array_equal(d, d.T)
    assert not np.diag(d).any()
    stations = pd.read_csv(SOURCE / 'dataset/PeMSD7_M_Station_Info_228.csv')
    assert len(stations) == 228 and stations['ID'].is_unique
    np.testing.assert_array_equal(stations.iloc[:, 0], np.arange(228))
    lat, lon = [np.radians(stations[c].values) for c in ['Latitude', 'Longitude']]
    hav = np.sin((lat[:, None] - lat[None, :]) / 2)**2
    hav += np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin((lon[:, None] - lon[None, :]) / 2)**2
    geo = 6371000 * 2 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))
    minimum_correlation = min(float(np.corrcoef(d[i], geo[i])[0, 1]) for i in range(228))
    assert minimum_correlation > 0.997
    counts = np.convolve(np.ones(268), np.ones(21))
    train = v[:9792].reshape(34, 288, 228)
    denom = 34 * counts.sum() * 228
    mean = float((train * counts[None, :, None]).sum() / denom)
    std = float(np.sqrt(((train - mean)**2 * counts[None, :, None]).sum() / denom))
    result = read('step1/agent2/smoke-final/result.json')
    np.testing.assert_allclose([mean, std], [result['normalization']['mean'], result['normalization']['std']], rtol=0, atol=1e-10)
    w = weight_matrix(str(ROOT / 'data/PeMSD7-M/PeMSD7_W_228.csv'))
    independent_w = np.exp(-(d / 10000)**2 / 0.1)
    independent_w *= (independent_w >= 0.5) * (1 - np.eye(228))
    np.testing.assert_array_equal(w, independent_w)
    assert np.count_nonzero(w) == 1664 and np.count_nonzero(w.sum(axis=1) == 0) == 3
    kernel = cheb_poly_approx(scaled_laplacian(w), 3, 228).astype(np.float32)
    assert kernel.shape == (228, 684) and np.isfinite(kernel).all()

    assert sha(ROOT / result['driver_snapshot']) == result['driver_sha256']
    assert sha(ROOT / 'step1/agent2/run_smoke.py') == result['driver_sha256']
    assert sha(ROOT / result['reference_config']) == result['reference_config_sha256']
    assert sha(ROOT / 'step1/agent2/requirements-lock.txt') == result['dependency_lock_sha256']
    with np.load(str(ROOT / 'step1/agent2/smoke-final/pre-save-probe.npz')) as probe_file:
        probe = {k: probe_file[k] for k in probe_file.files}
    stats = result['normalization']
    val = (seq_gen(1, v, 34, 21, 228, 288) - stats['mean']) / stats['std']
    np.testing.assert_array_equal(probe['input'], val[:3, :13])
    test = ((seq_gen(1, v, 39, 21, 228, 288) - stats['mean']) / stats['std'])[:50]
    graph = tf.Graph()
    checkpoint = str(ROOT / result['checkpoint'])
    with graph.as_default():
        saver = tf.train.import_meta_graph(checkpoint + '.meta')
    with tf.Session(graph=graph) as session:
        saver.restore(session, checkpoint)
        prediction = graph.get_collection('y_pred')[0]
        feed = {'data_input:0': probe['input'], 'keep_prob:0': 1.0}
        restored, loss = session.run([prediction, graph.get_tensor_by_name(result['restore']['loss_tensor'])], feed)
        np.testing.assert_array_equal(restored, probe['prediction'])
        assert float(loss) == float(probe['loss']) == result['restore']['loss_after']
        parameters = sum(int(np.prod(x.shape.as_list())) for x in graph.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES))
        assert parameters == result['parameters'] == 333604
        variables = graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES)
        assert len(variables) == 76
        assert all(np.isfinite(session.run(x)).all() for x in variables)
        assert session.run(graph.get_tensor_by_name('Variable:0')) == result['global_step'] == 2
        graph_kernels = graph.get_collection('graph_kernel')
        assert len(graph_kernels) == 1
        kernel_difference = float(np.max(np.abs(session.run(graph_kernels[0]) - kernel)))
        assert kernel_difference < 1e-6
        rollout, size = multi_pred(session, prediction, test, 50, 12, 9, np.array([2, 5, 8]))
        assert size == 50 and np.isfinite(rollout).all()
        metrics = evaluation(test[:, np.array([14, 17, 20])], rollout, stats).reshape(3, 3)
        reported = [[x['MAPE_fraction'], x['MAE'], x['RMSE']] for x in result['metrics_subset_only']]
        np.testing.assert_allclose(metrics, reported, rtol=0, atol=1e-10)
    summary = {
        'status': 'passed', 'reviewed_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'commit': commit, 'manifests': records,
        'source_comparison': 'Git blobs exact; Windows working checkout differs only by CRLF line endings',
        'pip_check': pip_check.strip(), 'dependency_lock_matches': True,
        'data': {'speed_shape': list(v.shape), 'finite_positive': True, 'archive_bytes_identical': True,
                 'minimum_distance_station_correlation': minimum_correlation, 'mean': mean, 'std': std,
                 'undirected_edges': 832, 'isolated_nodes': 3},
        'checkpoint_review': {'parameters': parameters, 'global_variables': len(variables), 'optimizer_steps': 2,
                              'prediction_max_abs_difference': float(np.max(np.abs(restored - probe['prediction']))),
                              'loss': float(loss), 'kernel_max_abs_difference': kernel_difference,
                              'metrics_max_abs_difference': float(np.max(np.abs(metrics - reported)))},
        'scope': 'Existing smoke independently restored and evaluated; no new training performed',
        'limitations': ['V columns have no sensor IDs; V/W alignment relies on paired author archive.',
                       'Upstream interpolation history and physical units not recoverable from CSV.',
                       'Baseline retains latest checkpoint; comparison needs validation rule.',
                       'Strict no-node-exchange control conflicts with original LayerNorm; resolve before implementation.']}
    (OUT / 'verification.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
