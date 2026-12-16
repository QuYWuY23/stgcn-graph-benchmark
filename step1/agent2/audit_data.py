"""Extract only PeMSD7(M), audit the author's data and record provenance."""
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'upstream/STGCN_IJCAI-18'
OUT = ROOT / 'step1/agent2'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data_dir = ROOT / 'data/PeMSD7-M'
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = SOURCE / 'dataset/PeMSD7_Full.zip'
    with zipfile.ZipFile(str(archive)) as z:
        for name in ['PeMSD7_V_228.csv', 'PeMSD7_W_228.csv']:
            (data_dir / name).write_bytes(z.read(name))
    v = pd.read_csv(data_dir / 'PeMSD7_V_228.csv', header=None).values
    d = pd.read_csv(data_dir / 'PeMSD7_W_228.csv', header=None).values
    stations_path = SOURCE / 'dataset/PeMSD7_M_Station_Info_228.csv'
    stations = pd.read_csv(stations_path)
    assert v.shape == (12672, 228) and d.shape == (228, 228)
    assert np.isfinite(v).all() and np.isfinite(d).all()
    assert len(stations) == 228 and stations['ID'].is_unique
    assert np.array_equal(stations.iloc[:, 0].values, np.arange(228))
    assert np.allclose(d, d.T) and np.allclose(np.diag(d), 0)
    # Independent geometric check of the station-list order against each distance row.
    lat, lon = [np.radians(stations[c].values) for c in ['Latitude', 'Longitude']]
    a = np.sin((lat[:, None] - lat[None, :]) / 2)**2
    a += np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin((lon[:, None] - lon[None, :]) / 2)**2
    geo_m = 6371000 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    upper = np.triu_indices(228, 1)
    positive_geo = geo_m[upper] > 0
    ratio = np.median(d[upper][positive_geo] / geo_m[upper][positive_geo])
    relative = np.abs(d[upper] - ratio * geo_m[upper]) / np.maximum(d[upper], 1e-12)
    row_corr = [float(np.corrcoef(d[i], geo_m[i])[0, 1]) for i in range(228)]
    sys.path.insert(0, str(SOURCE))
    from utils.math_graph import weight_matrix, scaled_laplacian, cheb_poly_approx
    w = weight_matrix(str(data_dir / 'PeMSD7_W_228.csv'))
    kernel = cheb_poly_approx(scaled_laplacian(w), 3, 228)
    assert np.isfinite(kernel).all()
    # Match overlapping-window weighting in the author's data_gen without allocating all windows.
    weights = np.zeros(288)
    for start in range(268):
        weights[start:start + 21] += 1
    train = v[:34 * 288].reshape(34, 288, 228)
    denom = 34 * weights.sum() * 228
    mean = float(np.sum(train * weights[None, :, None]) / denom)
    std = float(np.sqrt(np.sum((train - mean)**2 * weights[None, :, None]) / denom))
    files = [archive, stations_path, data_dir / 'PeMSD7_V_228.csv', data_dir / 'PeMSD7_W_228.csv']
    manifest = {'upstream_commit': subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD']).decode().strip(),
                'files': [{'path': p.relative_to(ROOT).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha(p)} for p in files]}
    report = {
        'speed': {'shape': list(v.shape), 'min': float(v.min()), 'max': float(v.max()), 'nonfinite': int((~np.isfinite(v)).sum()),
                  'zeros': int((v == 0).sum()), 'negative': int((v < 0).sum()), 'units': 'speed; physical unit not encoded in CSV'},
        'distance': {'shape': list(d.shape), 'min': float(d.min()), 'max': float(d.max()), 'max_asymmetry': float(np.max(np.abs(d - d.T)))},
        'node_order': {'station_ids': stations['ID'].tolist(), 'index_is_0_to_227': True,
                       'distance_to_haversine_median_ratio': float(ratio), 'relative_error_median': float(np.median(relative)),
                       'relative_error_max': float(np.max(relative)), 'row_correlation_min': min(row_corr),
                       'limitation': 'Geometry checks distance/station order. Speed columns have no IDs; V/W alignment relies on the paired author release, not independent station metadata.'},
        'split': {'days': [34, 5, 5], 'row_ranges_half_open': [[0, 9792], [9792, 11232], [11232, 12672]],
                  'windows': [9112, 1340, 1340], 'window_length': 21, 'day_slot': 288, 'cross_day_windows': False},
        'normalization': {'source': 'train overlapping 21-frame windows only', 'mean': mean, 'std_population': std},
        'missing_values': 'No NaN/Inf/zero/negative assumed: counts above are measured. Upstream interpolation not reproducible from already processed CSV.',
        'graph': {'sigma2': 0.1, 'epsilon': 0.5, 'distance_divisor': 10000, 'directed_nonzero': int(np.count_nonzero(w)),
                  'undirected_edges': int(np.count_nonzero(w) // 2), 'off_diagonal_density': float(np.count_nonzero(w) / (228 * 227)),
                  'isolated_nodes': int(np.count_nonzero(w.sum(axis=1) == 0)), 'kernel_shape': list(kernel.shape), 'kernel_finite': True}}
    (OUT / 'data-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    (OUT / 'data-audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
