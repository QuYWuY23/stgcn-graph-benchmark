from pathlib import Path
import numpy as np
import csv
root=Path(__file__).parent
rows=list(csv.DictReader((root/'results.csv').open()))
assert len(rows)==24
for name in ('hai','metro'):
    data=np.load(root/(name+'.npz'))
    a=data['raw']
    assert len(a)==1500 and np.isfinite(a).all()
    z=(a-a[:1000].mean(0))/a[:1000].std(0)
    t=data['time']
    print(name,t[0],t[-1],data['columns'])
    for k in [3,6,9]:
        idx=1250+np.arange(230)+11
        dt=(t[idx+k]-t[idx])/np.timedelta64(1,'s')
        print(k,dt.min(),dt.max())
    for g in ['last','corr','none','random']:
        sub=[r for r in rows if r['dataset']==name and r['graph']==g]
        assert [int(r['steps']) for r in sub]==[3,6,9]
        y=z[idx[:,None]+[3,6,9]]
        if g=='last':
            p=z[idx,None]
        else:
            m=np.load(root/(name+'_'+g+'.npz'))
            np.testing.assert_allclose(m['truth'][...,0],y,atol=1e-6)
            p=m['pred'][...,0]
            w=m['adjacency']
            assert np.allclose(w,w.T) and not w.diagonal().any()
            assert np.count_nonzero(w)==(0 if g=='none' else 2*len(w))
        e=p-y
        values=np.stack([abs(e).mean((0,2)),np.sqrt((e**2).mean((0,2)))],1)
        np.testing.assert_allclose(values,[[float(r['MAE_z']),float(r['RMSE_z'])] for r in sub],atol=1e-5)
        print(g,values.round(4).tolist())
