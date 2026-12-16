from pathlib import Path
import zipfile,hashlib
base=Path('upstream/STGCN_IJCAI-18')
with zipfile.ZipFile('paper64.zip','w',8) as z:
 for p in base.rglob('*.py'):
    s=p.read_text(encoding='utf8').replace('import tensorflow as tf','import tensorflow.compat.v1 as tf')
    s=s.replace('os.environ["CUDA_VISIBLE_DEVICES"] = "0"','').replace('tf.Session(config=config)','').replace('config = tf.ConfigProto()',"""tf.disable_v2_behavior()
assert tf.config.list_physical_devices('GPU')
import numpy as np, random
random.seed(2026)
np.random.seed(2026)
tf.set_random_seed(2026)
config = tf.ConfigProto()""")
    s=s.replace('[[1, 32, 64], [64, 32, 128]]','[[1, 64, 64], [64, 64, 64]]').replace('x_s, Ks, c_t, c_t)','x_s, Ks, c_t, 16)').replace('x_t, Kt, c_t, c_oo)','x_t, Kt, 16, c_oo)')
    s=s.replace("        for ix in tmp_idx:", "        assert np.isfinite(evl).all()\n        np.save('metrics.npy',evl)\n        np.save('pred.npy',y_test)\n        for ix in tmp_idx:") if p.name=='tester.py' else s
    compile(s,str(p),'exec')
    z.writestr(str(p.relative_to(base)),s)
 for f in Path('data/PeMSD7-M').glob('*.csv'): z.write(f,'dataset/'+f.name)
 z.writestr('job.sh',"""#!/bin/bash
set -eu
envdir=$HOME/stgcn_20261214/env
export LD_LIBRARY_PATH="$(find "$envdir/lib" -type d -path '*/nvidia/*/lib' | paste -sd:):${LD_LIBRARY_PATH:-}"
export TF_ENABLE_ONEDNN_OPTS=0 NVIDIA_TF32_OVERRIDE=0 TF_FORCE_GPU_ALLOW_GROWTH=true
nvidia-smi --query-gpu=name --format=csv
for phase in smoke full; do
 mkdir "$phase"
 (cd "$phase"; ln -s ../dataset dataset; mkdir -p output/models
 if [ "$phase" = smoke ]; then set -- --epoch 1 --save 1; else set -- --epoch 50 --save 10; fi
 "$envdir/bin/python" -u ../main.py "$@" > train.log
 tail -6 train.log)
done
""")
