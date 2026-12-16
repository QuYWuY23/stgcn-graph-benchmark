"""Run the unmodified author trainer/tester on a clearly bounded real-data subset."""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'upstream/STGCN_IJCAI-18'
OUT = ROOT / 'step1/agent2'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '2'
os.environ['TF_NUM_INTEROP_THREADS'] = '2'
sys.path.insert(0, str(SOURCE))

import numpy as np
import tensorflow as tf
from data_loader.data_utils import Dataset, data_gen
from utils.math_graph import weight_matrix, scaled_laplacian, cheb_poly_approx
from utils.math_utils import evaluation
from models import trainer
from models.tester import model_test, multi_pred


def main():
    started = time.perf_counter()
    started_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
    command = argparse.ArgumentParser()
    command.add_argument('--run-name', default='smoke')
    run_name = command.parse_args().run_name
    assert re.fullmatch(r'[A-Za-z0-9_-]+', run_name), 'Use a simple run directory name'
    RUN = OUT / run_name
    config_path = ROOT / 'step1/agent1/first-run-config.json'
    reference = json.loads(config_path.read_text(encoding='utf-8-sig'))
    commit = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD']).decode().strip()
    assert commit == reference['upstream_commit']
    assert not subprocess.check_output(['git', '-C', str(SOURCE), 'diff', '--name-only']).strip()
    assert not (RUN / 'result.json').exists(), 'Preserve previous run; archive it before rerunning.'
    for directory in [RUN, RUN / 'output/models', RUN / 'output/tensorboard']:
        directory.mkdir(parents=True, exist_ok=True)
    driver_bytes = Path(__file__).read_bytes()
    (RUN / 'execution-driver.py').write_bytes(driver_bytes)
    os.chdir(str(RUN))
    seed = 2026
    np.random.seed(seed)
    tf.set_random_seed(seed)
    args = argparse.Namespace(**reference['cli'])
    args.epoch, args.save = 1, 1
    blocks = reference['architecture']['blocks_argument']
    w = weight_matrix(str(ROOT / 'data/PeMSD7-M/PeMSD7_W_228.csv'))
    kernel = cheb_poly_approx(scaled_laplacian(w), args.ks, args.n_route)
    tf.add_to_collection(name='graph_kernel', value=tf.cast(tf.constant(kernel), tf.float32))
    loaded = data_gen(str(ROOT / 'data/PeMSD7-M/PeMSD7_V_228.csv'),
                      tuple(reference['data']['days_train_val_test']), args.n_route, args.n_his + args.n_pred)
    full_counts = {key: loaded.get_len(key) for key in ['train', 'val', 'test']}
    stats = loaded.get_stats()
    audit = json.loads((OUT / 'data-audit.json').read_text(encoding='utf-8'))
    np.testing.assert_allclose([stats['mean'], stats['std']],
                               [audit['normalization']['mean'], audit['normalization']['std_population']], atol=1e-10, rtol=0)
    limits = {'train': 100, 'val': 50, 'test': 50}
    inputs = Dataset({key: loaded.get_data(key)[:limit].copy() for key, limit in limits.items()}, stats)
    del loaded
    print('SMOKE CONFIG:', vars(args), flush=True)
    print('SOURCE COMMIT:', commit, 'SEED:', seed, flush=True)
    print('FULL WINDOW COUNTS:', full_counts, 'SUBSET:', limits, 'STATS:', stats, flush=True)
    captured = {}
    author_save = trainer.model_save
    author_build = trainer.build_model

    def observed_build(*build_args, **build_kwargs):
        loss, pred = author_build(*build_args, **build_kwargs)
        captured['train_loss_name'] = loss.name
        return loss, pred

    trainer.build_model = observed_build

    def observed_save(sess, global_steps, model_name):
        graph = sess.graph
        pred = graph.get_collection('y_pred')[0]
        x = graph.get_tensor_by_name('data_input:0')
        keep = graph.get_tensor_by_name('keep_prob:0')
        probe = inputs.get_data('val')[:3, :args.n_his + 1]
        prediction = sess.run(pred, {x: probe, keep: 1.0})
        loss = float(sess.run(graph.get_tensor_by_name(captured['train_loss_name']), {x: probe, keep: 1.0}))
        captured.update(prediction=prediction, probe=probe, loss=loss,
                        global_step=int(sess.run(global_steps)),
                        parameters=int(sum(np.prod(v.shape.as_list()) for v in tf.trainable_variables())),
                        global_variables=len(tf.global_variables()))
        assert captured['global_step'] == 2
        captured['variable_hashes'] = {v.name: hashlib.sha256(sess.run(v).tobytes()).hexdigest()
                                      for v in tf.global_variables()}
        author_save(sess, global_steps, model_name)
        np.savez(str(RUN / 'pre-save-probe.npz'), input=probe, prediction=prediction, loss=loss)

    trainer.model_save = observed_save
    training_started = time.perf_counter()
    trainer.model_train(inputs, blocks, args)
    training_seconds = time.perf_counter() - training_started
    # Exercise the author's own meta-graph import, checkpoint restore and recursive evaluation.
    model_test(inputs, 50, args.n_his, args.n_pred, args.inf_mode)
    graph = tf.Graph()
    latest = tf.train.latest_checkpoint('./output/models')
    with graph.as_default():
        saver = tf.train.import_meta_graph(latest + '.meta')
    with tf.Session(graph=graph) as sess:
        saver.restore(sess, latest)
        pred = graph.get_collection('y_pred')[0]
        restored = sess.run(pred, {'data_input:0': captured['probe'], 'keep_prob:0': 1.0})
        restored_loss = float(sess.run(graph.get_tensor_by_name(captured['train_loss_name']),
                                       {'data_input:0': captured['probe'], 'keep_prob:0': 1.0}))
        max_diff = float(np.max(np.abs(restored - captured['prediction'])))
        np.testing.assert_allclose(restored, captured['prediction'], rtol=0, atol=1e-6)
        np.testing.assert_allclose(restored_loss, captured['loss'], rtol=0, atol=1e-6)
        assert len(graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES)) == captured['global_variables']
        restored_hashes = {v.name: hashlib.sha256(sess.run(v).tobytes()).hexdigest()
                           for v in graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES)}
        assert restored_hashes == captured['variable_hashes'], 'A model/optimizer variable did not restore exactly'
        steps = np.array([2, 5, 8])
        prediction, count = multi_pred(sess, pred, inputs.get_data('test'), 50, 12, 9, steps)
        assert count == 50 and np.isfinite(prediction).all()
        metrics = evaluation(inputs.get_data('test')[:count, steps + 12], prediction, stats).reshape(3, 3)
    result = {'status': 'passed_smoke_only', 'started_at_utc': started_at, 'upstream_commit': commit,
              'driver_snapshot': (RUN / 'execution-driver.py').relative_to(ROOT).as_posix(),
              'driver_sha256': hashlib.sha256(driver_bytes).hexdigest(),
              'dependency_lock_sha256': hashlib.sha256((OUT / 'requirements-lock.txt').read_bytes()).hexdigest(),
              'reference_config': config_path.relative_to(ROOT).as_posix(),
              'reference_config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
              'seed': seed, 'seed_method': 'np.random.seed and tf.set_random_seed before graph construction',
              'execution_config': vars(args), 'blocks': blocks, 'full_window_counts': full_counts,
              'smoke_window_counts': limits, 'subset_selection': 'first windows of each original split; full train normalization retained',
              'normalization': stats, 'global_step': captured['global_step'], 'parameters': captured['parameters'],
              'checkpoint': str(Path(latest).resolve().relative_to(ROOT)).replace('\\', '/'),
              'restore': {'prediction_max_abs_difference': max_diff, 'loss_before': captured['loss'], 'loss_after': restored_loss,
                          'absolute_tolerance': 1e-6, 'reason': 'same CPU float32 graph/weights; permits only roundoff',
                          'global_variable_count': captured['global_variables'], 'all_variable_hashes_equal': True,
                          'loss_tensor': captured['train_loss_name']},
              'metrics_subset_only': [{'horizon_minutes': h, 'MAPE_fraction': float(row[0]), 'MAE': float(row[1]), 'RMSE': float(row[2])}
                                      for h, row in zip([15, 30, 45], metrics)],
              'seconds': {'trainer_including_validation_and_save': training_seconds, 'total_after_imports': time.perf_counter() - started},
              'environment': {'python': sys.version, 'tensorflow': tf.__version__, 'platform': platform.platform(),
                              'device': 'CPU; CUDA_VISIBLE_DEVICES=-1', 'thread_limits': [2, 2]},
              'limitations': ['Smoke subset is not a baseline result or paper comparison.', 'No full training performed.',
                              'Author latest-checkpoint semantics preserved; later comparison selection needs coordinator decision.']}
    (RUN / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('SMOKE RESULT:', json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
