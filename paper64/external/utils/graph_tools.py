"""Independent graph preparation; this module never imports or edits the model."""
import hashlib
import json

import numpy as np
from scipy.sparse.linalg import eigs


GENERATION_SEED = 314159
SPECTRAL_SEED = 271828


def array_hash(value):
    value = np.ascontiguousarray(value)
    header = json.dumps({'shape': list(value.shape), 'dtype': value.dtype.str},
                        sort_keys=True).encode('ascii')
    return hashlib.sha256(header + b'\n' + value.tobytes()).hexdigest()


def validate_adjacency(value, n=None):
    raw = np.asarray(value)
    if raw.dtype.kind not in 'buif' or raw.ndim != 2:
        raise ValueError('Expected a real numeric square adjacency')
    if raw.shape[0] < 1 or raw.shape[0] != raw.shape[1]:
        raise ValueError('Expected a nonempty square adjacency')
    if n is not None and raw.shape != (n, n):
        raise ValueError('Node count does not match data')
    w = np.array(raw, dtype=np.float64, copy=True)
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError('Weights must be finite and nonnegative')
    if np.any(np.diag(w) != 0):
        raise ValueError('Self loops are forbidden; T0 retains the own-node signal')
    if np.max(np.abs(w - w.T)) > 1e-8 + 1e-6 * np.max(np.abs(w)):
        raise ValueError('Adjacency must be symmetric within the declared tolerance')
    return w


def distance_adjacency(distances, sigma2=0.1, epsilon=0.5, divisor=10000.0):
    """Explicit distance-only builder. Ready adjacency must bypass this function."""
    d = validate_adjacency(distances)
    if not np.isfinite([sigma2, epsilon, divisor]).all():
        raise ValueError('Distance parameters must be finite')
    if sigma2 <= 0 or divisor <= 0 or not 0 <= epsilon <= 1:
        raise ValueError('Invalid distance parameters')
    scaled = d / divisor
    with np.errstate(over='ignore'):
        gaussian = np.exp(-(scaled * scaled) / sigma2)
    return gaussian * (gaussian >= epsilon) * (1 - np.eye(len(d)))


def no_edges(n):
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError('n must be a positive integer')
    return np.zeros((n, n), dtype=np.float64)


def random_matched(reference, seed=GENERATION_SEED):
    """Uniform E distinct unordered pairs, independently permuted source weights."""
    w = validate_adjacency(reference)
    upper = np.triu_indices(len(w), 1)
    weights = w[upper][w[upper] > 0]
    rng = np.random.RandomState(seed)  # local MT19937; training RNG is untouched
    chosen = rng.choice(len(upper[0]), size=len(weights), replace=False)
    shuffled = rng.permutation(weights)
    result = np.zeros_like(w)
    i, j = upper[0][chosen], upper[1][chosen]
    result[i, j] = shuffled
    result[j, i] = shuffled
    return result


def prepare_supports(adjacency, k=3):
    w = validate_adjacency(adjacency)
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k < 1:
        raise ValueError('k must be a positive integer')
    n = len(w)
    degrees = w.sum(axis=1)
    if not np.isfinite(degrees).all():
        raise ValueError('Degree overflow')
    laplacian = -w
    laplacian[np.diag_indices(n)] = degrees
    # Preserve the author operation order, including zero rows at isolated nodes.
    for i in range(n):
        for j in range(n):
            if degrees[i] > 0 and degrees[j] > 0:
                laplacian[i, j] /= np.sqrt(degrees[i] * degrees[j])
    if not np.isfinite(laplacian).all():
        raise ValueError('Laplacian contains nonfinite values')
    if not np.any(w):
        lambda_max, method = 2.0, 'empty_graph_convention_lambda_2'
    elif n <= 2:
        lambda_max = float(np.linalg.eigvalsh(laplacian)[-1])
        method = 'small_graph_dense_eigvalsh'
    else:
        v0 = np.random.RandomState(SPECTRAL_SEED).normal(size=n)
        lambda_max = float(eigs(laplacian, k=1, which='LR', v0=v0)[0][0].real)
        method = 'author_ARPACK_LR_with_fixed_v0'
    if not np.isfinite(lambda_max) or lambda_max <= 0:
        raise ValueError('Nonempty graph requires a positive finite eigenvalue')
    scaled = 2 * laplacian / lambda_max - np.eye(n)
    terms = [np.eye(n)]
    if k > 1:
        terms.append(scaled.copy())
    for _ in range(2, k):
        terms.append(2 * scaled @ terms[-1] - terms[-2])
    kernel = np.concatenate(terms, axis=1)
    model_kernel = kernel.astype(np.float32)
    if not np.isfinite(kernel).all() or not np.isfinite(model_kernel).all():
        raise ValueError('Supports contain nonfinite values')
    metadata = {'k': int(k), 'lambda_max': lambda_max, 'spectral_method': method,
                'spectral_seed': SPECTRAL_SEED if n > 2 and np.any(w) else None,
                'adjacency_sha256': array_hash(w), 'scaled_sha256': array_hash(scaled),
                'supports_float64_sha256': array_hash(kernel),
                'supports_float32_sha256': array_hash(model_kernel)}
    return scaled, kernel, model_kernel, metadata


def graph_statistics(adjacency):
    w = validate_adjacency(adjacency)
    n = len(w)
    degree = np.count_nonzero(w, axis=1)
    strength = w.sum(axis=1)
    positive = w[np.triu_indices(n, 1)]
    positive = positive[positive > 0]
    return {'nodes': n, 'edges_undirected': int(len(positive)),
            'density': float(2 * len(positive) / (n * (n - 1))) if n > 1 else 0.0,
            'degree_min_mean_max': [int(degree.min()), float(degree.mean()), int(degree.max())],
            'strength_min_mean_max': [float(strength.min()), float(strength.mean()), float(strength.max())],
            'isolates': int(np.count_nonzero(degree == 0)), 'trace': float(np.trace(w)),
            'max_asymmetry': float(np.max(np.abs(w - w.T))),
            'positive_weight_min_max': [float(positive.min()), float(positive.max())] if len(positive) else None}
