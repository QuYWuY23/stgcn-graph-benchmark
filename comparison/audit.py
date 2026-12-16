from pathlib import Path
import csv, hashlib, json
import numpy as np

out = Path(__file__).resolve().parent
root = out.parent
suite = out/'samcs/step3/agent2/runs/comparison/nodnn'
graphs = ['original','no_edges','random_matched']
seeds = [2026,2027,2028]
metrics = ['mae','rmse','mape_percent']
times = [15,30,45]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name, rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        csv.writer(f).writerows(rows)
values = np.empty((3,3,3,3))
runs = [['graph','seed','minutes',*metrics,'selected_epoch','train_val_save_s','gpu_peak_GiB','rss_GiB']]
pairs = [['graph_minus_original','seed','minutes',*metrics]]
raw = np.loadtxt(root/'data/PeMSD7-M/PeMSD7_V_228.csv',delimiter=',')
truth = raw[-1440:].reshape(5,288,228)[:,np.arange(268)[:,None]+[14,17,20]].reshape(1340,3,228)
for i,seed in enumerate(seeds):
    for j,g in enumerate(graphs):
        d = suite/f'{g}-seed{seed}'
        def load(name):
            return json.loads((d/name).read_text(encoding='utf8'))
        r = load('result.json')
        config = load('run.json')
        assert r['status']=='completed' and r['final_split']=='test'
        assert r['graph']['name']==g and r['training_seed']==seed
        assert sha(root/r['graph']['adjacency'])==r['graph']['adjacency_sha256']
        assert sha(d/'execution-driver.py')==config['driver_sha256']
        for name,h in config['source_sha256'].items():
            assert sha(d/'source'/name)==h
        common = [config[k] for k in ['source_sha256','driver_sha256','cli','series_sha256','architecture']]
        if i==j==0: reference=common
        assert common==reference and r['trainable_parameters']==333604
        epochs = [json.loads(x) for x in (d/'epochs.jsonl').read_text().splitlines()]
        assert [x['global_step'] for x in epochs]==list(range(183,9151,183))
        key = (r['initial_trainable_sha256'],[x['train_indices_sha256'] for x in epochs])
        if j==0: paired=key
        assert paired==key
        c = load('candidates.json')
        assert [x['epoch'] for x in c]==[10,20,30,40,50]
        for x in c:
            assert np.isclose(np.mean([m['mae'] for m in x['validation']]),x['validation_mean_mae'])
            for name,h in x['sha256'].items():
                assert sha(d/'checkpoint'/name)==h
        best=min(c,key=lambda x:(x['validation_mean_mae'],x['epoch']))
        assert best['epoch']==r['selected_epoch'] and best['sha256']==r['checkpoint_sha256']
        a=np.load(d/'test-predictions.npz')
        y=a['truth'][...,0]*a['std']+a['mean']
        np.testing.assert_allclose(y,truth,atol=1e-8,rtol=0)
        pred=a['predictions'][...,0].swapaxes(0,1).astype(float)*a['std']+a['mean']
        err=abs(pred-y)
        v=np.stack([err.mean((0,2)),np.sqrt((err**2).mean((0,2))),100*(err/(y+1e-5)).mean((0,2))],axis=1)
        test=[x for x in csv.DictReader((d/'metrics.csv').open()) if x['split']=='test']
        assert [int(x['horizon_minutes']) for x in test]==times and np.isfinite(v).all()
        recorded=np.array([[float(x[m]) for m in metrics] for x in test])
        np.testing.assert_allclose(v,recorded,atol=1e-5,rtol=0)
        values[i,j]=recorded
        for k,t in enumerate(times):
            runs.append([g,seed,t,*recorded[k],best['epoch'],r['seconds']['training_validation_checkpoint'],r['gpu_memory']['peak']/2**30,r['memory']['peak_rss_kib']/2**20])
            if j: pairs.append([g,seed,t,*(recorded[k]-values[i,0,k])])
save('runs.csv',runs)
save('paired.csv',pairs)
summary=[['graph','minutes','metric','n','mean','sd','delta_vs_original','delta_sd']]
for j,g in enumerate(graphs):
    for k,t in enumerate(times):
        for l,m in enumerate(metrics):
            x=values[:,j,k,l]
            diff=x-values[:,0,k,l]
            summary.append([g,t,m,len(x),x.mean(),x.std(ddof=1),diff.mean(),diff.std(ddof=1)])
save('summary.csv',summary)
print('9 runs verified')
