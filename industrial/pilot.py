from pathlib import Path
import gzip,sys,hashlib,csv,json
import numpy as np
import pandas as pd
from argparse import Namespace
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'step3/agent3/source'))
import tensorflow as tf
from models.trainer import build_training_graph
from utils.graph_tools import random_matched
fields={'hai':'P1_FT01 P1_FT02 P1_FT03 P1_LIT01 P1_PIT01 P1_PIT02 P1_TIT01 P1_TIT02','metro':'TP2 TP3 H1 DV_pressure Reservoirs Oil_temperature Motor_current'}
def data(name):
    cols=fields[name].split()
    if name=='metro':
        fragment=base/'metro1500.csv'
        assert hashlib.sha256(fragment.read_bytes()).hexdigest()=='20a2a6df811b87af475dd0f8d9376e7d7b9dffe6bac98db01f4a1cd519d8e1f0'
        f=fragment.open('rb')
        time='timestamp'
    else:
        f=gzip.open(base/'hai.csv.gz')
        time='time'
    with f:
        x=pd.read_csv(f,usecols=[time]+cols,nrows=30000)
    times=pd.to_datetime(x[time])
    delta=times.diff().dt.total_seconds()
    step=10 if name=='metro' else 1
    idx=np.flatnonzero((~delta.isin([9,10] if name=="metro" else [1])).values)
    start=next(int(i) for i,j in zip(idx,list(idx[1:])+[len(x)]) if j-i>=1500)
    a=x[cols].values[start:start+1500].astype(float)
    assert np.isfinite(a).all()
    sd=a[:1000].std(0)
    print(name,times[start],sd,flush=True)
    assert np.min(sd)>1e-8
    z=(a-a[:1000].mean(0))/sd
    np.savez(base/(name+'.npz'),raw=a,time=times.values[start:start+1500],columns=cols)
    corr=abs(np.corrcoef(z[:1000].T))
    i,j=np.triu_indices(len(cols),1)
    ids=np.argsort(-corr[i,j])[:len(cols)]
    w=np.zeros_like(corr)
    w[i[ids],j[ids]]=corr[i[ids],j[ids]]
    w+=w.T
    def windows(b):
        return np.stack([b[i:i+21] for i in range(len(b)-20)]).astype('f')[...,None]
    return [windows(b) for b in (z[:1000],z[1000:1250],z[1250:])],w

def score(y,p):
    e=p-y
    return np.stack([abs(e).mean((0,2,3)),np.sqrt((e**2).mean((0,2,3)))],1)
def train(name,label,w,tr,va,te):
    tf.reset_default_graph()
    tf.set_random_seed(2026)
    rng=np.random.RandomState(2026)
    args=Namespace(n_his=12,n_route=len(w),batch_size=50,lr=.001,opt='RMSProp',kt=3,ks=3)
    m=build_training_graph(w,[[1,32,64],[64,32,128]],args,len(tr))
    saver=tf.train.Saver()
    path=str(base/(name+'_'+label))
    with tf.Session(config=tf.ConfigProto(intra_op_parallelism_threads=2,inter_op_parallelism_threads=2,device_count={'GPU':0})) as sess:
        sess.run(tf.global_variables_initializer())
        def predict(batch):
            x=batch[:,:13].copy()
            x[:,12]=0
            preds=[]
            for _ in range(9):
                pred=sess.run(m.prediction,{m.inputs:x,m.keep_prob:1.})
                x[:,:11]=x[:,1:12].copy()
                x[:,11]=pred
                preds.append(pred)
            return np.stack(preds[2::3],1)
        best=np.inf
        for epoch in range(1,4):
            order=rng.permutation(len(tr))
            for i in range(0,len(order),50):
                sess.run(m.train_op,{m.inputs:tr[order[i:i+50],:13],m.keep_prob:1.})
            v=score(va[:,14::3],predict(va))[:,0].mean()
            print(name,label,epoch,v,flush=True)
            if v<best:
                best=v
                selected=epoch
                saver.save(sess,path,write_meta_graph=False,write_state=False)
        saver.restore(sess,path)
        p=predict(te)
        np.savez(path+'.npz',adjacency=w,pred=p,truth=te[:,14::3])
        return selected,p
if __name__=='__main__':
    with open(base/'results.csv','w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['dataset','graph','epoch','steps','MAE_z','RMSE_z'])
        for name in fields:
            (tr,va,te),w=data(name)
            for label,a in [('last',None),('corr',w),('none',w*0),('random',random_matched(w))]:
                epoch,p=(0,te[:,11:12]) if a is None else train(name,label,a,tr,va,te)
                for k,vals in zip([3,6,9],score(te[:,14::3],p)):
                    writer.writerow([name,label,epoch,k,*vals])
                f.flush()

