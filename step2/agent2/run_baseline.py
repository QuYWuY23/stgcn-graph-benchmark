"""Instrument the unchanged TF1 author trainer; retain its full baseline protocol."""
import argparse
import ctypes
import datetime
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'step2/agent2'
UPSTREAM = ROOT / 'upstream/STGCN_IJCAI-18'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '2'
os.environ['TF_NUM_INTEROP_THREADS'] = '2'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def memory():
    """Windows lifetime process high-water marks, not sampled approximations."""
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in [
                'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage',
                'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage']]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return {'unavailable': str(ctypes.WinError(ctypes.get_last_error()))}
    return {'peak_working_set_bytes': counters.PeakWorkingSetSize,
            'peak_pagefile_usage_bytes': counters.PeakPagefileUsage,
            'current_working_set_bytes': counters.WorkingSetSize,
            'method': 'Windows GetProcessMemoryInfo PROCESS_MEMORY_COUNTERS_EX; process lifetime high-water marks'}


def hardware():
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
        cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in [
                'total_physical', 'available_physical', 'total_pagefile', 'available_pagefile',
                'total_virtual', 'available_virtual', 'available_extended_virtual']]
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return {'cpu': cpu, 'logical_cpus': os.cpu_count(), 'physical_memory_bytes': status.total_physical,
            'available_physical_memory_bytes_at_start': status.available_physical,
            'device': 'CPU only; CUDA_VISIBLE_DEVICES=-1', 'tensorflow_thread_limits': [2, 2],
            'hardware_method': 'Windows CPU registry and GlobalMemoryStatusEx; CIM access unavailable'}


def main():
    clock_start = time.perf_counter()
    started_at = now()
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='baseline-seed2026')
    options = parser.parse_args()
    import re
    assert re.fullmatch(r'[A-Za-z0-9_-]+', options.run_name)
    run = OUT / options.run_name
    assert not run.exists(), 'Preserve existing run; choose a new name.'
    # Enforce the dependency even when called without the PowerShell launcher.
    check = subprocess.run(['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                            str(ROOT / 'workflow/check-progress.ps1')], cwd=str(ROOT),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    gate_output = check.stdout.decode('utf-8', errors='replace')
    assert check.returncode in (0, 1) and 'step1: PASSED' in gate_output and 'Current phase: step2' in gate_output, gate_output
    config_path = ROOT / 'step1/agent1/first-run-config.json'
    reference = json.loads(config_path.read_text(encoding='utf-8-sig'))
    commit = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD']).decode().strip()
    assert commit == reference['upstream_commit']
    assert not subprocess.check_output(['git', '-C', str(UPSTREAM), 'status', '--porcelain', '--untracked-files=no']).strip()
    data_manifest = json.loads((ROOT / 'step1/agent2/data-manifest.json').read_text(encoding='utf-8-sig'))
    for item in data_manifest['files']:
        assert sha(ROOT / item['path']) == item['sha256'], item['path']
    run.mkdir(parents=True)
    (run / 'workflow-check.log').write_text(gate_output, encoding='utf-8')
    source = run / 'source'
    source.mkdir()
    paths = subprocess.check_output(['git', '-C', str(UPSTREAM), 'ls-files', '-z']).decode().split('\0')
    source_files = []
    for relative in filter(None, paths):
        # Large original archive remains hash-pinned in the data manifest.
        if relative.startswith(('dataset/', 'figures/')):
            continue
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(UPSTREAM / relative), str(target))
        source_files.append({'path': target.relative_to(ROOT).as_posix(), 'sha256': sha(target)})
    shutil.copyfile(str(Path(__file__)), str(run / 'execution-driver.py'))
    shutil.copyfile(str(config_path), str(run / 'reference-config.json'))
    shutil.copyfile(str(ROOT / 'step1/agent2/requirements-lock.txt'), str(run / 'requirements-lock.txt'))
    write_json(run / 'source-manifest.json', {'upstream_commit': commit, 'files': source_files})
    sys.path.insert(0, str(source))
    import numpy as np
    import tensorflow as tf
    from data_loader.data_utils import data_gen
    from utils.math_graph import weight_matrix, scaled_laplacian, cheb_poly_approx
    from utils.math_utils import evaluation
    from models import trainer
    from models.tester import model_test, multi_pred
    seed = 2026
    np.random.seed(seed)
    tf.set_random_seed(seed)
    args = argparse.Namespace(**reference['cli'])
    assert args.epoch == 50 and args.save == 10
    blocks = reference['architecture']['blocks_argument']
    for folder in ['output/models', 'output/tensorboard']:
        (run / folder).mkdir(parents=True)
    os.chdir(str(run))
    adjacency = weight_matrix(str(ROOT / 'data/PeMSD7-M/PeMSD7_W_228.csv'))
    supports = cheb_poly_approx(scaled_laplacian(adjacency), args.ks, args.n_route)
    tf.add_to_collection('graph_kernel', tf.cast(tf.constant(supports), tf.float32))
    np.savez(str(run / 'original-graph.npz'), adjacency=adjacency, supports=supports.astype(np.float32))
    inputs = data_gen(str(ROOT / 'data/PeMSD7-M/PeMSD7_V_228.csv'),
                      tuple(reference['data']['days_train_val_test']), args.n_route, args.n_his + args.n_pred)
    counts = {key: inputs.get_len(key) for key in ['train', 'val', 'test']}
    assert counts == {'train': 9112, 'val': 1340, 'test': 1340}
    stats = inputs.get_stats()
    audit = json.loads((ROOT / 'step1/agent2/data-audit.json').read_text(encoding='utf-8-sig'))
    np.testing.assert_allclose([stats['mean'], stats['std']],
                              [audit['normalization']['mean'], audit['normalization']['std_population']], rtol=0, atol=1e-10)
    manifest = {'status': 'running', 'started_at_utc': started_at, 'pid': os.getpid(),
                'upstream_commit': commit, 'upstream_step1_fingerprint': sha(ROOT / 'step1/gate.json'),
                'command': 'powershell -NoProfile -ExecutionPolicy Bypass -File step2/agent2/run-baseline.ps1 -RunName ' + options.run_name,
                'seed': seed, 'seed_method': 'np.random.seed and tf.set_random_seed before graph construction',
                'execution_config': vars(args), 'blocks': blocks, 'window_counts': counts, 'normalization': stats,
                'checkpoint_rule': 'author latest checkpoint after epoch 50; not validation-best',
                'source_snapshot': source.relative_to(ROOT).as_posix(), 'source_changes': 'none',
                'driver_sha256': sha(run / 'execution-driver.py'),
                'reference_config_sha256': sha(run / 'reference-config.json'),
                'dependency_lock_sha256': sha(run / 'requirements-lock.txt'),
                'data_manifest': data_manifest, 'hardware': hardware(),
                'environment': {'python': sys.version, 'tensorflow': tf.__version__, 'numpy': np.__version__,
                                'platform': platform.platform()},
                'instrumentation': 'wrappers observe build, inference and save; original return values and operations preserved',
                'gpu_memory': 'not applicable: CPU-only run'}
    write_json(run / 'manifest.json', manifest)
    print('BASELINE START:', json.dumps(manifest, ensure_ascii=False), flush=True)
    captured = {}
    author_build, author_save, author_inference = trainer.build_model, trainer.model_save, trainer.model_inference
    inference_records = []
    expected_steps = int(math.ceil(counts['train'] / args.batch_size)) * args.epoch

    def observed_build(*build_args, **build_kwargs):
        loss, pred = author_build(*build_args, **build_kwargs)
        captured['loss_tensor'] = loss.name
        captured['parameters'] = int(sum(np.prod(v.shape.as_list()) for v in tf.trainable_variables()))
        return loss, pred

    def observed_inference(*inference_args, **inference_kwargs):
        start = time.perf_counter()
        result = author_inference(*inference_args, **inference_kwargs)
        record = {'epoch': len(inference_records) + 1, 'finished_at_utc': now(),
                  'inference_seconds': time.perf_counter() - start,
                  'running_validation_component_minima': result[0].tolist(),
                  'author_test_vector_last_validation_improvement': result[1].tolist(),
                  'elapsed_seconds': time.perf_counter() - clock_start, 'memory': memory()}
        inference_records.append(record)
        with (run / 'epochs.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        write_json(run / 'progress.json', {'status': 'training', **record})
        return result

    def observed_save(sess, global_steps, model_name):
        step = int(sess.run(global_steps))
        if step == expected_steps:
            graph = sess.graph
            probe = inputs.get_data('val')[:3, :args.n_his + 1].copy()
            feed = {'data_input:0': probe, 'keep_prob:0': 1.0}
            prediction, loss = sess.run([graph.get_collection('y_pred')[0],
                                         graph.get_tensor_by_name(captured['loss_tensor'])], feed)
            assert np.isfinite(prediction).all() and np.isfinite(loss)
            captured.update(global_step=step, probe=probe, prediction=prediction, loss=float(loss),
                            variable_hashes={v.name: hashlib.sha256(sess.run(v).tobytes()).hexdigest()
                                             for v in tf.global_variables()})
            np.savez(str(run / 'equivalence-input.npz'), input=probe, prediction=prediction, loss=loss)
        author_save(sess, global_steps, model_name)
        with (run / 'saves.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'step': step, 'finished_at_utc': now(), 'memory': memory()}) + '\n')

    trainer.build_model, trainer.model_inference, trainer.model_save = observed_build, observed_inference, observed_save
    training_start = time.perf_counter()
    trainer.model_train(inputs, blocks, args)
    training_seconds = time.perf_counter() - training_start
    assert len(inference_records) == args.epoch and captured['global_step'] == expected_steps == 9150
    before_test_memory = memory()
    write_json(run / 'progress.json', {'status': 'author_final_test', 'completed_epochs': args.epoch,
                                      'finished_at_utc': now(), 'training_seconds': training_seconds})
    # Preserve main.py's final evaluation batch size (1340), not the training batch size.
    test_start = time.perf_counter()
    model_test(inputs, inputs.get_len('test'), args.n_his, args.n_pred, args.inf_mode)
    author_test_seconds = time.perf_counter() - test_start
    graph = tf.Graph()
    latest = tf.train.latest_checkpoint('./output/models')
    with graph.as_default():
        saver = tf.train.import_meta_graph(latest + '.meta')
    with tf.Session(graph=graph) as sess:
        saver.restore(sess, latest)
        variables = graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES)
        restored_hashes = {v.name: hashlib.sha256(sess.run(v).tobytes()).hexdigest() for v in variables}
        assert captured['variable_hashes'] == restored_hashes
        pred = graph.get_collection('y_pred')[0]
        restored, loss = sess.run([pred, graph.get_tensor_by_name(captured['loss_tensor'])],
                                  {'data_input:0': captured['probe'], 'keep_prob:0': 1.0})
        np.testing.assert_allclose(restored, captured['prediction'], rtol=0, atol=1e-6)
        np.testing.assert_allclose(loss, captured['loss'], rtol=0, atol=1e-6)
        steps = np.array([2, 5, 8])
        metric_rows = {}
        for split in ['val', 'test']:
            # Same author multi_pred; bounded batches for the exported machine-readable predictions.
            predictions, count = multi_pred(sess, pred, inputs.get_data(split), args.batch_size,
                                             args.n_his, args.n_pred, steps)
            assert count == counts[split] and np.isfinite(predictions).all()
            truth = inputs.get_data(split)[:count, steps + args.n_his]
            metrics = evaluation(truth, predictions, stats).reshape(3, 3)
            np.savez_compressed(str(run / (split + '-predictions.npz')), prediction_normalized=predictions,
                                truth_normalized=truth, steps=steps, mean=stats['mean'], std=stats['std'])
            metric_rows[split] = [{'horizon_minutes': horizon, 'MAPE_fraction': float(row[0]),
                                   'MAPE_percent': float(100 * row[0]), 'MAE': float(row[1]), 'RMSE': float(row[2])}
                                  for horizon, row in zip([15, 30, 45], metrics)]
    result = {'status': 'completed_full_repository_baseline', 'finished_at_utc': now(),
              'completed_epochs': len(inference_records), 'global_step': expected_steps,
              'parameters': captured['parameters'], 'checkpoint': Path(latest).resolve().relative_to(ROOT).as_posix(),
              'checkpoint_rule': manifest['checkpoint_rule'], 'metrics': metric_rows,
              'restore': {'all_global_variable_hashes_equal': True, 'global_variable_count': len(restored_hashes),
                          'prediction_max_abs_difference': float(np.max(np.abs(restored - captured['prediction']))),
                          'loss_before': captured['loss'], 'loss_after': float(loss), 'absolute_tolerance': 1e-6,
                          'tolerance_reason': 'same CPU float32 graph and weights; roundoff only',
                          'loss_tensor': captured['loss_tensor']},
              'seconds': {'trainer_including_validation_and_saves': training_seconds,
                          'author_final_test': author_test_seconds, 'total_driver': time.perf_counter() - clock_start},
              'memory_before_final_test': before_test_memory, 'memory_after_all_evaluation': memory(),
              'limitations': ['Repository configuration differs from the paper; see step1/agent1/settings.md.',
                             'Latest checkpoint is not validation-best; inclusion in comparison is conditional on protocol compatibility.',
                             'MAPE follows author denominator truth+1e-5 without masking.',
                             'Epoch records contain running component minima, not metrics of one checkpoint.',
                             'One training seed cannot establish between-seed uncertainty or graph contribution.']}
    write_json(run / 'variable-hashes.json', restored_hashes)
    write_json(run / 'result.json', result)
    manifest.update(status='completed', finished_at_utc=result['finished_at_utc'])
    write_json(run / 'manifest.json', manifest)
    write_json(run / 'progress.json', {'status': 'completed', 'finished_at_utc': result['finished_at_utc']})
    print('BASELINE RESULT:', json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
