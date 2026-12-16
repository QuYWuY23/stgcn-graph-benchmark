"""Numerical and intervention checks for independent graph preparation."""
import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '2'
os.environ['TF_NUM_INTEROP_THREADS'] = '2'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / 'upstream/STGCN_IJCAI-18'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SOURCE))

import numpy as np
import pandas as pd
import tensorflow as tf
from graph_tools import (array_hash, distance_adjacency, graph_statistics, no_edges,
                         prepare_supports, random_matched, validate_adjacency)
from utils.math_graph import weight_matrix, scaled_laplacian, cheb_poly_approx
from models.layers import gconv, layer_norm
from data_loader.data_utils import seq_gen

OUT = HERE / 'artifacts'
DETAILS = {}


def load(name, kind='adjacency'):
    return np.load(str(OUT / (name + '_' + kind + '.npy')), allow_pickle=False)


class GraphChecks(unittest.TestCase):
    def test_01_original_adjacency_and_supports_match_author(self):
        path = ROOT / 'data/PeMSD7-M/PeMSD7_W_228.csv'
        expected_w = weight_matrix(str(path))
        np.testing.assert_array_equal(load('original'), expected_w)
        expected_l = scaled_laplacian(expected_w)
        expected_k = cheb_poly_approx(expected_l, 3, 228)
        actual_l = load('original', 'scaled_laplacian')
        actual_k = load('original', 'supports_float64')
        np.testing.assert_allclose(actual_l, expected_l, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(actual_k, expected_k, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(load('original', 'supports_float32'), expected_k.astype(np.float32),
                                   atol=1e-6, rtol=1e-5)
        DETAILS['original_max_abs_error'] = {
            'scaled_float64': float(np.max(np.abs(actual_l - expected_l))),
            'supports_float64': float(np.max(np.abs(actual_k - expected_k))),
            'supports_float32': float(np.max(np.abs(load('original', 'supports_float32') - expected_k.astype(np.float32))))}

    def test_02_invalid_adjacencies_rejected(self):
        invalid = [np.zeros((2, 3)), np.zeros((0, 0)), np.zeros(3),
                   np.eye(3), [[0, -1], [-1, 0]], [[0, np.nan], [np.nan, 0]],
                   [[0, np.inf], [np.inf, 0]], [[0, 1], [0, 0]],
                   np.zeros((3, 3), dtype=complex), np.zeros((3, 3), dtype=object),
                   [['0', '1'], ['1', '0']]]
        for item in invalid:
            with self.subTest(shape=np.shape(item)):
                with self.assertRaises(ValueError):
                    validate_adjacency(item)
        with self.assertRaises(ValueError):
            validate_adjacency(no_edges(3), n=4)
        for k in [0, -1, 1.2, True]:
            with self.assertRaises(ValueError):
                prepare_supports(no_edges(3), k)

    def test_03_ready_weights_preserved(self):
        w = np.array([[0, 0.15, 0], [0.15, 0, 0.7], [0, 0.7, 0]])
        before = w.copy()
        result = validate_adjacency(w)
        prepare_supports(w)
        np.testing.assert_array_equal(w, before)
        np.testing.assert_array_equal(result, before)
        self.assertFalse(np.shares_memory(result, w))
        for dtype in [np.int64, bool]:
            self.assertEqual(validate_adjacency(np.array([[0, 1], [1, 0]], dtype=dtype)).dtype, np.float64)

    def test_04_empty_graph_convention(self):
        for n in [1, 2, 7, 228]:
            scaled, kernel, _, meta = prepare_supports(no_edges(n))
            np.testing.assert_array_equal(scaled, -np.eye(n))
            np.testing.assert_array_equal(kernel, np.concatenate([np.eye(n), -np.eye(n), np.eye(n)], axis=1))
            self.assertEqual(meta['lambda_max'], 2)
            self.assertTrue(np.isfinite(kernel).all())

    def test_05_small_graph_and_isolate(self):
        for n in [2, 4]:
            w = no_edges(n)
            w[0, 1] = w[1, 0] = 0.75
            scaled, kernel, _, _ = prepare_supports(w)
            expected = no_edges(n)
            expected[0, 1] = expected[1, 0] = -1
            for i in range(2, n):
                expected[i, i] = -1
            np.testing.assert_allclose(scaled, expected, atol=1e-12, rtol=0)
            for term in np.split(kernel, 3, axis=1):
                for node in range(2, n):
                    others = np.arange(n) != node
                    np.testing.assert_array_equal(term[node, others], 0)
                    np.testing.assert_array_equal(term[others, node], 0)

    def test_06_polynomial_matrix_product_and_layout(self):
        w = np.array([[0, .2, .6], [.2, 0, .8], [.6, .8, 0]])
        scaled, kernel, _, _ = prepare_supports(w, 4)
        t0, t1, t2, t3 = np.split(kernel, 4, axis=1)
        np.testing.assert_array_equal(t0, np.eye(3))
        np.testing.assert_array_equal(t1, scaled)
        np.testing.assert_allclose(t2, 2 * scaled @ scaled - np.eye(3), atol=1e-14)
        np.testing.assert_allclose(t3, 2 * scaled @ t2 - scaled, atol=1e-14)
        self.assertGreater(np.max(np.abs(t2 - (2 * scaled * scaled - np.eye(3)))), .1)
        self.assertEqual(prepare_supports(w, 1)[1].shape, (3, 3))

    def test_07_random_density_weights_and_reproducibility(self):
        original, random = load('original'), load('random_matched')
        np.testing.assert_array_equal(random, random_matched(original))
        self.assertFalse(np.array_equal(random, random_matched(original, seed=314160)))
        self.assertFalse(np.array_equal(random > 0, original > 0))
        upper = np.triu_indices(228, 1)
        np.testing.assert_array_equal(np.sort(original[upper]), np.sort(random[upper]))
        self.assertEqual(graph_statistics(original)['edges_undirected'], 832)
        self.assertEqual(graph_statistics(random)['edges_undirected'], 832)
        np.testing.assert_array_equal(np.diag(random), 0)
        np.testing.assert_array_equal(random, random.T)
        np.testing.assert_array_equal(random_matched(no_edges(1)), no_edges(1))

    def test_08_rng_and_input_unchanged(self):
        np.random.seed(734)
        state = np.random.get_state()
        w = load('original')
        before = array_hash(w)
        random_matched(w)
        prepare_supports(w)
        after = np.random.get_state()
        self.assertEqual(state[0], after[0])
        np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])
        self.assertEqual(before, array_hash(w))

    def test_09_graph_replacement_no_stale_supports(self):
        a, b = load('original'), load('random_matched')
        a1, b1, a2 = [prepare_supports(w)[2] for w in [a, b, a]]
        np.testing.assert_array_equal(a1, a2)
        self.assertFalse(np.array_equal(a1, b1))

    def test_10_artifact_hashes_and_node_order(self):
        manifest = json.loads((OUT / 'graph_manifest.json').read_text(encoding='utf-8'))
        ids = np.load(str(OUT / 'node_order.npy'), allow_pickle=False)
        source_ids = pd.read_csv(SOURCE / 'dataset/PeMSD7_M_Station_Info_228.csv')['ID'].values
        np.testing.assert_array_equal(ids, source_ids)
        self.assertEqual(array_hash(ids), manifest['node_order']['array_sha256'])
        for record in manifest['inputs']:
            self.assertEqual(hashlib.sha256((ROOT / record['path']).read_bytes()).hexdigest(), record['sha256'])
        for graph in manifest['graphs']:
            self.assertEqual(graph['node_order_sha256'], array_hash(ids))
            for record in graph['arrays'].values():
                path = ROOT / record['path']
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record['file_sha256'])
                self.assertEqual(array_hash(np.load(str(path), allow_pickle=False)), record['array_sha256'])

    def test_11_real_fixture_matches_author_window_generator(self):
        info = json.loads((OUT / 'equivalence_inputs.json').read_text(encoding='utf-8'))
        fixture = np.load(str(OUT / 'equivalence_windows.npy'), allow_pickle=False)
        speed = pd.read_csv(ROOT / 'data/PeMSD7-M/PeMSD7_V_228.csv', header=None, nrows=39 * 288).values
        reference = {'train': seq_gen(1, speed, 0, 21, 228, 288),
                     'val': seq_gen(5, speed, 34, 21, 228, 288)}
        mean, std = info['normalization']['mean'], info['normalization']['std_population']
        for i, record in enumerate(info['windows']):
            expected = ((reference[record['split']][record['window_index']] - mean) / std).astype(np.float32)
            np.testing.assert_array_equal(fixture[i], expected)
            self.assertLessEqual(record['row_end_exclusive'], 39 * 288)
        self.assertEqual(list(fixture.shape), [94, 21, 228, 1])
        self.assertEqual(array_hash(fixture), info['array_sha256'])
        self.assertEqual(hashlib.sha256((OUT / 'equivalence_windows.npy').read_bytes()).hexdigest(), info['file_sha256'])
        self.assertEqual([b['size'] for b in info['batches']], [1, 50, 3, 40])
        self.assertTrue(np.isfinite(fixture).all())

    def test_12_author_gconv_no_cross_node_exchange(self):
        max_other, min_own = 0.0, float('inf')
        cases = 0
        for seed in [17, 31, 47]:
            rng = np.random.RandomState(seed)
            n, channels, outputs, k = 6, 2, 3, 3
            kernel = prepare_supports(no_edges(n), k)[2]
            theta = rng.uniform(.1, 1, (channels * k, outputs)).astype(np.float32)
            # Nonzero known gain avoids cancellation concealing a broken test.
            theta.reshape(channels, k, outputs)[:, 1, :] *= .01
            x = rng.uniform(.2, 1, (2, n, channels)).astype(np.float32)
            graph = tf.Graph()
            with graph.as_default():
                tf.add_to_collection('graph_kernel', tf.constant(kernel))
                inputs = tf.placeholder(tf.float32, [None, n, channels])
                output = gconv(inputs, tf.constant(theta), k, channels, outputs)
            with tf.Session(graph=graph) as session:
                base = session.run(output, {inputs: x})
                expected = np.einsum('bni,io->bno', x, np.sum(theta.reshape(channels, k, outputs) *
                                                                           np.array([1, -1, 1])[None, :, None], axis=1))
                np.testing.assert_allclose(base, expected, rtol=1e-6, atol=1e-6)
                for node in range(n):
                    changed = x.copy()
                    changed[:, node, :] += .5
                    delta = session.run(output, {inputs: changed}) - base
                    other = float(np.max(np.abs(delta[:, np.arange(n) != node, :])))
                    own = float(np.max(np.abs(delta[:, node, :])))
                    max_other, min_own = max(max_other, other), min(min_own, own)
                    self.assertEqual(other, 0)
                    self.assertGreater(own, .01)
                    cases += 1
        DETAILS['author_gconv_intervention'] = {'cases': cases, 'max_other_node_change': max_other,
                                               'min_perturbed_node_change': min_own}

    def test_13_layernorm_remaining_node_dependence_demonstrated(self):
        graph = tf.Graph()
        with graph.as_default():
            inputs = tf.placeholder(tf.float32, [1, 1, 3, 2])
            output = layer_norm(inputs, 'diagnostic_only')
            initialize = tf.global_variables_initializer()
        original = np.array([[[[1, 2], [3, 4], [5, 8]]]], dtype=np.float32)
        changed = original.copy()
        changed[:, :, 0, :] += 7
        with tf.Session(graph=graph) as session:
            session.run(initialize)
            delta = session.run(output, {inputs: changed}) - session.run(output, {inputs: original})
        other_change = float(np.max(np.abs(delta[:, :, 1:, :])))
        self.assertGreater(other_change, .1)
        DETAILS['layernorm_counterexample'] = {'max_other_node_change': other_change,
                                               'strict_full_model_control': 'unresolved; graph-only pass is insufficient'}

    def test_14_original_tracked_checkout_unchanged(self):
        diff = subprocess.check_output(['git', '-C', str(SOURCE), 'diff', 'HEAD', '--name-only'])
        self.assertEqual(diff.strip(), b'')


def main():
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(GraphChecks))
    report = {'status': 'passed' if result.wasSuccessful() else 'failed',
              'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
              'details': DETAILS, 'tensorflow': tf.__version__, 'device': 'CPU, 2 intra/inter-op threads',
              'scope': 'independent graphs, real inputs and author operators; no full-baseline model equivalence or training',
              'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [HERE / 'graph_tools.py', HERE / 'prepare.py', HERE / 'verify.py']}}
    (HERE / 'verification.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
