"""Capture final execution environment and SHA256 evidence; never updates a gate."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'step1/agent2'
SOURCE = ROOT / 'upstream/STGCN_IJCAI-18'


def entry(p):
    return {'path': p.relative_to(ROOT).as_posix(), 'bytes': p.stat().st_size,
            'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}


def main():
    import numpy
    import pandas
    import scipy
    import tensorflow as tf
    environment = {'python': sys.version, 'executable': str(Path(sys.executable).relative_to(ROOT)),
                   'platform': platform.platform(), 'processor': platform.processor(), 'logical_cpus': os.cpu_count(),
                   'versions': {'tensorflow': tf.__version__, 'numpy': numpy.__version__, 'scipy': scipy.__version__, 'pandas': pandas.__version__},
                   'cuda_for_smoke': 'disabled; CPU only',
                   'peak_memory': 'not instrumented in step1 smoke; no peak value claimed'}
    (OUT / 'environment.json').write_text(json.dumps(environment, indent=2), encoding='utf-8')
    clean = subprocess.check_output(['git', '-C', str(SOURCE), 'status', '--porcelain', '--untracked-files=no']).decode()
    assert not clean.strip(), 'Tracked upstream files were changed'
    tracked = subprocess.check_output(['git', '-C', str(SOURCE), 'ls-files']).decode().splitlines()
    source = {'commit': subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD']).decode().strip(),
              'tracked_worktree_clean': True, 'files': [entry(SOURCE / p) for p in tracked]}
    (OUT / 'source-files.json').write_text(json.dumps(source, indent=2), encoding='utf-8')
    runtime_inputs = [ROOT / 'runtime/downloads/python-3.7.9-embed-amd64.zip', ROOT / 'runtime/downloads/get-pip.py',
                      ROOT / 'runtime/python37/python37._pth']
    (OUT / 'runtime-inputs.json').write_text(json.dumps([entry(p) for p in runtime_inputs], indent=2), encoding='utf-8')
    artifacts = sorted(p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name != 'evidence-hashes.json')
    (OUT / 'evidence-hashes.json').write_text(json.dumps([entry(p) for p in artifacts], indent=2), encoding='utf-8')
    print('Evidence files:', len(artifacts), 'Upstream clean:', not clean.strip())


if __name__ == '__main__':
    main()
