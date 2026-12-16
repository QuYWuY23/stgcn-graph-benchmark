from pathlib import Path
import subprocess, hashlib, zipfile, json
import os
os.environ.pop('PSModulePath',None)
report=subprocess.check_output(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File','workflow/check-progress.ps1']).decode()
if 'Current phase: comparison' not in report: raise RuntimeError(report)
q=Path('step3/agent2')
config=json.loads((q/'queue.json').read_text())
ref=Path(config['reference_config'])
manifest=Path(config['graph_manifest'])
files=[q/'queue.json',ref,ref.with_name('requirements-lock.txt'),manifest,manifest.with_name('node_order.npy'),Path(config['series_csv'])]
files.extend(Path(item['arrays']['adjacency']['path']) for item in json.loads(manifest.read_text())['graphs'])
files.extend(p for p in Path('step3/agent3/source').rglob('*') if p.suffix=='.py' or p.name=='LICENSE')
src=(q/'run_queue.py').read_text(encoding='utf8')
src=src.replace('import msvcrt','import fcntl, resource, datetime').replace('msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)','fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)')
src=src.replace('from run_baseline import hardware, memory, now, write_json',"""
def hardware():
    return dict(host=platform.node(), cpu=Path('/proc/cpuinfo').read_text().split('model name')[-1].splitlines()[0], job=os.getenv('SLURM_JOB_ID'), cpus=os.getenv('SLURM_CPUS_PER_TASK'))
def memory():
    return dict(peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_json(path, data):
    path.write_text(json.dumps(data,indent=2),encoding='utf8')
""")
src=src[:src.index('def gate(')]+"""
def gate(mode):
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],cwd=str(ROOT),check=True)
    report=(ROOT/'local-check.txt').read_text()
    if 'Current phase: comparison' not in report or 'step3: PASSED' not in report:
        raise RuntimeError(report)
    if not os.getenv('SLURM_JOB_ID'):
        raise RuntimeError('Slurm allocation required')
    return report

"""+src[src.index('def run_inputs('):]
src=src.replace('    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"', '    print("Slurm GPU",os.getenv("CUDA_VISIBLE_DEVICES"))').replace('import tensorflow as tf',"""import tensorflow.compat.v1 as tf
    tf.disable_v2_behavior()
    if not tf.config.list_physical_devices('GPU'):
        raise RuntimeError('No GPU')
    """).replace('device_count={"GPU": 0}', 'allow_soft_placement=True').replace('"not applicable, CPU only"', 'tf.config.experimental.get_memory_info("GPU:0")')
src=src.replace('        initial_weights =', """        if smoke:
            batch = np.load(str(ROOT/'equivalence-input.npz'))
            with graph.as_default():
                tf.train.Saver(var_list=model['trainable']).restore(session,str(ROOT/'STGCN-9150'))
            md=tf.RunMetadata()
            prediction, loss = session.run([model['predictions'],model['loss']],
                {model['inputs']:batch['input'],model['keep']:1.0},
                options=tf.RunOptions(trace_level=tf.RunOptions.FULL_TRACE),run_metadata=md)
            ops=[n.node_name for d in md.step_stats.dev_stats if 'GPU:0' in d.device.upper() for n in d.node_stats if 'MatMul' in n.node_name or 'Conv2D' in n.node_name]
            print('GPU operations',ops[:5],'max absolute difference',np.max(abs(prediction-batch['prediction'])),loss,batch['loss'])
            if not ops: raise RuntimeError('No model GPU kernels')
            np.testing.assert_allclose(prediction,batch['prediction'],atol=1e-4,rtol=1e-4)
            np.testing.assert_allclose(loss,batch['loss'],atol=1e-4,rtol=1e-4)
            session.run(model['initialize'])
        initial_weights =""")
compile(src,'linux_queue.py','exec')
bundle={p.as_posix():p.read_bytes() for p in files}
for k in list(bundle):
    if k.endswith('.py'): bundle[k]=bundle[k].replace(b'import tensorflow as tf',b'import tensorflow.compat.v1 as tf')
for f in [ref.with_name('equivalence-input.npz'),*ref.parent.glob('output/models/STGCN-9150.*')]:
    if f.suffix!='.meta': bundle[f.name]=f.read_bytes()
bundle['step3/agent2/linux_queue.py']=src.encode()
bundle['local-check.txt']=report.encode()
bundle['run.sh']=b"""#!/bin/bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
sha256sum --quiet -c SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="$PWD/env/bin/python"
export LD_LIBRARY_PATH="$(find "$PWD/env/lib" -type d -path '*/nvidia/*/lib' | paste -sd:):${LD_LIBRARY_PATH:-}"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export NVIDIA_TF32_OVERRIDE=0
export TF_ENABLE_ONEDNN_OPTS=0 PYTHONFAULTHANDLER=1
nvidia-smi --query-gpu=name,driver_version --format=csv
uv pip freeze --python "$PY" > "versions-$SLURM_JOB_ID.txt"
exec "$PY" -B -u step3/agent2/linux_queue.py --source step3/agent3/source "$@"
"""
bundle['SHA256SUMS']=''.join(hashlib.sha256(v).hexdigest()+'  '+k+chr(10) for k,v in bundle.items()).encode()
with zipfile.ZipFile('stgcn-gpu.zip','w',zipfile.ZIP_DEFLATED) as z:
    for k,v in bundle.items(): z.writestr(k,v)
print(hashlib.sha256(Path('stgcn-gpu.zip').read_bytes()).hexdigest())
