"""Replay Fig. 4 and Table VII from the exported scores alone. Python and NumPy only."""
import csv
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parents[1]/'generated_data'
def read(k):
    with (P/(k+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
items=read('risk_items')
assert len(items)==7578
for name in ['banking77','clinc150']:
    rows=[r for r in items if r['task']==name]
    n=len(rows)
    assert [int(r['row']) for r in rows]==list(range(1,n+1))
    scores=np.array([[float(r['mix50_top_probability']),float(r['svm_margin'])] for r in rows])
    losses=np.array([[int(r['mix50_error']),int(r['svm_error'])] for r in rows])
    assert np.isfinite(scores).all()
    ranked=np.argsort(-scores,axis=0,kind='stable')
    for r in read('risk_curves'):
        if r['task']!=name:continue
        m=['Laya','SVM'].index(r['model']);k=round(n*int(r['target_pct'])/100)
        assert k==int(r['selected'])
        assert losses[ranked[:k,m],m].sum()==int(r['errors'])
        np.testing.assert_allclose(losses[ranked[:k,m],m].mean(),float(r['risk']),atol=1e-12)
    assert all(len(np.unique(scores[:,m]))==n for m in (0,1)) or not any(int(r['tie_at_cutoff']) for r in read('risk_curves') if r['task']==name)
    # Independent implementation using sorted bootstrap row indices and stable sorting.
    sizes=[round(n*q/100) for q in [50,80,100]]
    def compute(i):
        perm=np.argsort(-scores[i],axis=0,kind='stable')
        y=np.take_along_axis(losses[i],perm,axis=0)
        return np.cumsum(y[:,0]-y[:,1])[np.array(sizes)-1]/sizes
    full=compute(np.arange(n))
    rng=np.random.default_rng(20261213)
    sample=np.stack([compute(np.sort(rng.integers(0,n,n))) for _ in range(2000)])
    check=np.vstack([full,np.quantile(sample,[.025,.975],axis=0)]).T
    cmp=np.array([[float(r[k]) for k in ('delta','low','high')] for r in read('risk_contrasts') if r['task']==name])
    np.testing.assert_allclose(check,cmp,atol=1e-12,rtol=0)
    print(f'{name}: {n} requests, 40 curve points and 3 paired contrasts verified.')
