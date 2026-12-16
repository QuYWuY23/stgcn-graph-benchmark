"""Load a frozen PeMSD7(M) adjacency paired with the original speed columns."""
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from utils.graph_tools import array_hash, validate_adjacency


GRAPH_MANIFEST = Path('step2/agent3/artifacts/graph_manifest.json')
GRAPH_MANIFEST_SHA256 = '21689ddbaa7022fe4b4ca6f80933c445d6b3074b43d6238f261540eca488defc'
SPEED_CSV = Path('data/PeMSD7-M/PeMSD7_V_228.csv')


class GraphInput(NamedTuple):
    adjacency: np.ndarray
    node_ids: np.ndarray
    adjacency_sha256: str
    node_order_sha256: str


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_graph_manifest(root):
    path = Path(root) / GRAPH_MANIFEST
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != GRAPH_MANIFEST_SHA256:
        raise ValueError('Frozen graph manifest has changed: ' + str(path))
    return json.loads(content.decode('utf-8-sig'))


def read_array(path, record):
    if file_sha256(path) != record['file_sha256']:
        raise ValueError('Unexpected file SHA256: ' + str(path))
    matrix = np.load(str(path), allow_pickle=False)
    if array_hash(matrix) != record['array_sha256']:
        raise ValueError('Unexpected array SHA256: ' + str(path))
    return matrix


def load_pems_graph(root, name, speed_csv):
    """Verify the paired dataset and node order before returning ready adjacency."""
    root = Path(root)
    manifest = read_graph_manifest(root)
    variants = {record['name']: record for record in manifest['graphs']}
    if name not in variants:
        raise ValueError('Unknown graph variant: ' + name)
    hashes = {entry['path']: entry['sha256'] for entry in manifest['inputs']}
    if file_sha256(speed_csv) != hashes[SPEED_CSV.as_posix()]:
        raise ValueError('Speed file is not the paired PeMSD7(M) archive member')
    order = manifest['node_order']
    nodes = read_array((root / GRAPH_MANIFEST).with_name('node_order.npy'), order)
    if nodes.shape != (228,) or len(np.unique(nodes)) != 228:
        raise ValueError('Expected 228 distinct sensor IDs in the frozen node order')
    variant = variants[name]
    if variant['node_order_sha256'] != order['array_sha256']:
        raise ValueError('Graph and data node order disagree')
    adjacency_record = variant['arrays']['adjacency']
    matrix = read_array(root / adjacency_record['path'], adjacency_record)
    adjacency = validate_adjacency(matrix, n=len(nodes))
    return GraphInput(adjacency, nodes, adjacency_record['array_sha256'], order['array_sha256'])
