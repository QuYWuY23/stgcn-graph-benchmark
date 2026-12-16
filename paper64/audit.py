from pathlib import Path
import numpy as np, zipfile, re, sys, json, os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
d=Path(__file__).resolve().parent
os.chdir(d.parent)
log=(d/'full/train.log').read_text()
times=re.findall(r'Epoch +\d+ Training Time ([\d.]+)s',log)
assert len(times)==50
v=np.loadtxt('data/PeMSD7-M/PeMSD7_V_228.csv',delimiter=',').reshape(44,288,228)
def windows(x):
 return np.stack([x[:,i:i+21] for i in range(268)],axis=1).reshape(-1,21,228,1)
train=windows(v[:34])
mu,sd=train.mean(),train.std()
y=windows(v[-5:])[:,[14,17,20]].transpose(1,0,2,3)
pred=np.load(d/'full/pred.npy')
err=abs(pred*sd+mu-y)
m=lambda x:x.mean(axis=(1,2,3))
metrics=np.stack([m(err/(y+1e-5)),m(err),np.sqrt(m(err**2))],1)
print(metrics,sum(map(float,times)),flush=True)
np.testing.assert_allclose(metrics.ravel(),np.load(d/'full/metrics.npy'),atol=2e-5)
import tensorflow as tf
with zipfile.ZipFile('paper64.zip') as z:
 for name in z.namelist():
  if name.endswith('.py'): z.extract(name,d/'author')
for p in Path('step3/agent3/source').rglob('*.py'):
 q=d/'external'/p.relative_to('step3/agent3/source')
 q.parent.mkdir(exist_ok=True,parents=True)
 q.write_text(p.read_text(encoding='utf8').replace('x_s, Ks, c_t, c_t, kernel','x_s, Ks, c_t, 16, kernel').replace('x_t, Kt, c_t, c_oo','x_t, Kt, 16, c_oo'),encoding='utf8')
batch=((train[:1,:13]-mu)/sd).astype('float32')
def run(src,name):
 sys.path.insert(0,str(d/src))
 for k in list(sys.modules):
  if k.split('.')[0] in ('models','utils'): del sys.modules[k]
 from models.base_model import build_model
 A=np.load('step2/agent3/artifacts/'+name+'_adjacency.npy')
 with tf.Graph().as_default() as g,tf.Session() as sess:
  x=tf.placeholder(tf.float32,[None,13,228,1])
  blocks=[[1,64,64],[64,64,64]]
  if src=='author':
   from utils.math_graph import scaled_laplacian,cheb_poly_approx
   tf.add_to_collection('graph_kernel',tf.constant(cheb_poly_approx(scaled_laplacian(A),3,228),dtype=tf.float32))
   loss,pred=build_model(x,12,3,3,blocks,1.)
  else:
   loss,pred=build_model(x,12,3,3,blocks,1.,adjacency=A)
   ops=[op for op in g.get_operations() if op.type=='MatMul' and op.inputs[1].name=='chebyshev_supports:0']
   assert len(ops)==2
   np.testing.assert_allclose(sess.run(ops[0].inputs[1]),np.load('step2/agent3/artifacts/'+name+'_supports_float32.npy'),atol=1e-5)
  tf.train.Saver().restore(sess,str(d/'full/output/models/STGCN-9150'))
  return sess.run([loss,pred]+([] if src=='author' else [o.outputs[0] for o in ops]),{x:batch})
ref=run('author','original')
a,b,c=[run('external',k) for k in ['original','random_matched','original']]
diff=lambda u,v:[float(np.max(abs(i-j))) for i,j in zip(u,v)]
result=dict(metrics=metrics.tolist(),train_seconds=sum(map(float,times)),order=['loss','prediction','block1','block2'],equivalence=diff(ref,a),change=diff(a,b),restore=diff(a,c))
print(result)
for i,j in zip(ref,a): np.testing.assert_allclose(i,j,atol=1e-4,rtol=1e-5)
assert min(diff(a,b)[1:])>0 and max(diff(a,c))==0
(d/'audit.json').write_text(json.dumps(result,indent=2))
