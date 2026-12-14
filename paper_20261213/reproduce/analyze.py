"""Rebuild all exhibit data and the paired selective-risk analysis. Run with project .venv."""
from pathlib import Path
import sys, json, csv, hashlib, collections
import numpy as np
from scipy.special import softmax
from scipy.stats import beta
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import sklearn
P=Path(__file__).resolve().parents[1]
ROOT=P.parent
D=P/'generated_data'
D.mkdir(exist_ok=True)
R=ROOT/'reports'
A=ROOT/'artifacts'
E='scale50_evaluation/'
src={}
def verify(path,expected=None):
    name=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else 'first_seed_external/'+path.relative_to(first).as_posix()
    dig=hashlib.sha256(path.read_bytes()).hexdigest()
    if expected: assert dig==expected,name
    src[name]=dig
    return path
def load(k):
    return json.loads(verify(R/(k+'.json')).read_text('utf8'))
def lines(p,digest=None):
    with verify(p,digest).open(encoding='utf8') as f: return list(map(json.loads,f))
def write(name,rows):
    rows=list(rows)
    with (D/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        out=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        out.writeheader()
        out.writerows(rows)
def save(name,z):
    (D/(name+'.json')).write_text(json.dumps(z,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-8)
def measure(cell,rs):
    if 'goemotions' in cell:
        return f1_score([r['gold'] for r in rs],[r['prediction'] for r in rs],average='macro')
    if 'helpsteer' in cell and 'preference' not in cell:
        return np.mean([abs(r['expected_score']-r['gold']) for r in rs])
    return np.mean([r['prediction']==r['gold'] for r in rs])
man=load('expanded_decision_corpus_v2_manifest')
group={}; identity={}; freq=collections.Counter()
with verify(ROOT/man['corpus'],man['corpus_sha256']).open(encoding='utf8') as f:
    for row in map(json.loads,f):
        role=row['split']
        assert group.setdefault(row['group_id'],role)==role and row['id'] not in identity
        identity[row['id']]=(row['group_id'],role)
        freq[row['dataset']+'/'+role]+=1
assert freq==man['counts_by_dataset_and_split'] and len(identity)==100000
print('groups',len(group),flush=True)
summary=load('decision_data_scale_replication_summary')
plan=load('decision_data_scale_plan')
first=Path(load('decision_data_scale_results')['artifact_dir'])
write('corpus',[dict(dataset=k.split('/')[0],role=k.split('/')[1],decisions=v) for k,v in sorted(freq.items())])
save('design',dict(groups=len(group),decisions=len(identity),roles=man['counts_by_split'],base=plan['base_model'],
                  unique_training=plan['train_counts'],selected=load(E+'selection'),sklearn=sklearn.__version__))
scale=[]; scores={}; selected={}
for seed,filename in summary['individual_results'].items():
    report=load(filename[8:-5])
    pl=load(filename[8:-5].replace('_results','_plan'))
    verify(ROOT/filename.replace('_results','_plan'),report['plan_sha256'])
    assert pl['evaluation_ids']==plan['evaluation_ids']
    for arm in ['10k','50k']:
        ids=pl['train_ids'][arm]
        assert len(ids)==50000 and set(ids)==set(plan['train_ids'][arm])
        assert all(identity[i][1]=='train' for i in ids)
        assert set(collections.Counter(ids).values())=={5 if arm=='10k' else 1}
        for cell,idx in plan['evaluation_ids'].items():
            path=Path(report['artifact_dir'])/'evaluation'/arm/f'{cell}_predictions.jsonl'
            rows=lines(path,report['predictions_sha256'][arm][cell])
            assert [r['id'] for r in rows]==idx
            assert all(identity[r['id']][0]==r['group_id'] and identity[r['id']][1] in ('test','confirmation') for r in rows)
            if seed=='20261219' and arm=='50k' and cell in ['banking77','clinc150']: selected[cell]=rows
            scores[seed,arm,cell]=measure(cell,rows)
            if cell=='goemotions':
                scores[seed,arm,'goemotions_human_disagreement']=measure(cell,[r for r in rows if r['category']=='difficult'])
    for cell,m in summary['metrics'].items():
        for arm in ('10k','50k'):close(scores[seed,arm,cell],m[arm]['by_seed'][seed])
        h=summary['50k_minus_10k'][cell]; details=h['by_seed'][seed]
        close(scores[seed,'50k',cell]-scores[seed,'10k',cell],details['delta'])
        scale.append(dict(task=cell,seed=seed,n=details['count'],groups=details['groups'],base=m['base']['mean'],
            repeated_10k=scores[seed,'10k',cell],unique_50k=scores[seed,'50k',cell],delta=details['delta'],
            low=details['paired_95_ci'][0],high=details['paired_95_ci'][1],mean_delta=h['mean'],sd_delta=h['sample_sd']))
    print('42-file check, finished seed',seed,flush=True)
write('scale',scale)
main=load(E+'main')['results']; data=[]
for task,z in (main|load(E+'external')['results']).items():
    if not isinstance(z,dict):continue
    b=z['paired']
    for arm in ['delivered','50k']:
        x=z[arm]
        q=dict(task=task,arm=arm,n=b['count'],groups=b['groups'],delta_50k_minus_delivered=b['delta'],
            low=b['paired_95_ci'][0],high=b['paired_95_ci'][1],T=x.get('temperature'))
        for k in ('labels','native','calibrated'):
            q.update({k+'_'+a:t for a,t in x.get(k,{}).items() if not isinstance(t,list)})
        data.append(q)
write('paired_and_calibration',data)
order=load(E+'order')['results']
write('order',[dict(task=d,model=a,**{k:v for k,v in z.items() if not isinstance(v,(list,dict))},
            **{'gate_'+k:v for k,v in z.get('gate',{}).items()}) for a,it in order.items() for d,z in it.items()])
write('votes',[dict(model=a,task=d,n=z['count'],groups=z['groups'],**{k:z[k]['vote_ce'] for k in
                ['native','majority_temperature','vote_temperature','majority_platt','vote_platt']},
                delta=z['vote_minus_majority_temperature']['vote_ce'][0],low=z['vote_minus_majority_temperature']['vote_ce'][1],
                high=z['vote_minus_majority_temperature']['vote_ce'][2]) for a,it in load(E+'votes')['results'].items() for d,z in it.items()])
write('timing',[dict(model=a,peak_gib=z['peak_gib'],throughput=z['all']['serial_requests_per_second'],**z['all']['full_ms']) for a,z in load(E+'timing')['summary'].items()])
guards=[]
for name in [E+'scope','banking_transfer/results','banking_guard/results']:
    for domain,u in load(name)['panels'].items():
        if domain in ('negative_balance','dstc8_inside'):continue
        for arm,m in u.get('metrics',u).items():
            if not isinstance(m,dict) or 'false_accepts' not in m:continue
            n,k=m['oos_total'],m['false_accepts']; upper=beta.ppf(.95,k+1,n-k);close(upper,m['upper95_one_sided'])
            guards.append(dict(study=name,source=domain,arm=arm,in_n=m.get('id_total'),accepted=m.get('id_accepted'),
                in_errors=m.get('accepted_errors'),coverage=m.get('id_coverage'),correct_coverage=(m['id_accepted']-m['accepted_errors'])/m['id_total'] if m.get('id_total') else None,
                out_n=n,false_accepts=k,false_rate=k/n,upper=upper,pass_5pct=upper<.05))
write('routing_policies',guards)
bank=[]
for run in load('banking77_multiseed/summary')['runs']:
    r=run['test']
    for arm in ['control','hard']:
        pred=lines(ROOT/r['predictions'][arm])
        assert len(pred)==3080
        close(np.mean([x['gold_intent']==x['prediction_intent'] for x in pred]),r[arm]['end_to_end_accuracy'])
    bank.append(dict(dataset='banking77',seed=run['seed'],n=3080,control=r['control']['end_to_end_accuracy'],hard=r['hard']['end_to_end_accuracy']))
cl=load('clinc150_pilot_comparison')
bank.append(dict(dataset='clinc150',seed=cl['training_seed'],n=4500,**{a:r['end_to_end_accuracy'] for a,r in cl['slices']['full_test']['models'].items()}))
write('hard_candidates',bank)
binary=[]
for s in load('goemotions_vote_supervision/summary')['seeds']:
    for a,v in load(f'goemotions_vote_supervision/seed_{s}_results')['models'].items():
        m=v['metrics']['difficult']
        binary.append(dict(seed=s,arm=a,n=m['count'],threshold=v['threshold_fit']['threshold'],fixed=m['fixed']['macro_f1'],
                       tuned=m['calibrated']['macro_f1'],auroc=m['auroc'],vote_ce=m['vote_cross_entropy']))
write('hard_comments',binary)
write('exposure',[dict(task=k,**v['means'],gap=v['matched_gap_mean'],sd=v['matched_gap_sd']) for k,v in load('target_exposure/summary')['endpoints'].items()])
write('score_budget',[dict(source=d,model=a,prompts=k,mae=z['mae']['mean'],rank=z['within_prompt_accuracy']['mean']) for d,t in load('score_calibration_budget/results')['metrics'].items() for a,m in t.items() for k,z in m.items()])
save('additional_checks',dict(ordinal=load('helpsteer2_ordinal_comparison')['primary_confirmation_result'],gates=load(E+'order_diagnostics'),scope=load(E+'scope_policy')['policies'],svm_cut=load('rejection_coverage/policy')['svm_threshold']))
# New comparison. Match the domain IDs and the eight labels. Rank separately at equal coverage.
# In each paired question bootstrap re-rank both models, keeping the two scores for a draw together.
audit=load('paper_routing_audit')
save('routing_comparisons',audit)
idx=set(plan['train_ids']['50k'])
risk=[];pair=[];decomp=[];per_item=[]
for d,pred in selected.items():
    n=len(pred); gold=np.array([r['gold'] for r in pred]); out=np.array([r['prediction'] for r in pred])
    conf=softmax(np.array([r['log_probabilities'] for r in pred])/main[d]['50k']['temperature'],axis=1).max(1)
    srcfile=ROOT/'data/processed/banking77_hard7_train.jsonl' if d=='banking77' else ROOT/load('clinc150_manifest')['files']['train_hard8']['path']
    train=[r for r in lines(srcfile) if r['id'] in idx]
    records={r['id']:r for r in lines(ROOT/f'data/processed/{d}_retrieved8_test.jsonl')}
    test=[records[r['id']] for r in pred]
    assert all(t['gold_intent']==r['gold'] and t['candidate_intents']==r['candidate_labels'] for t,r in zip(test,pred))
    assert len(train)==plan['train_counts']['50k'][d]
    assert not set(r['state'].strip().casefold() for r in train)&set(r['state'].strip().casefold() for r in test)
    vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True,max_features=120000,dtype=np.float32)
    svm=LinearSVC(C=1,dual=True,random_state=20261212,max_iter=3000)
    svm.fit(vec.fit_transform([r['state'] for r in train]),[r['gold_intent'] for r in train])
    assert svm.n_iter_<3000
    values=svm.decision_function(vec.transform([r['state'] for r in test]))
    cols={y:j for j,y in enumerate(svm.classes_)}
    mask=np.zeros_like(values,dtype=bool)
    for i,t in enumerate(test):mask[i,[cols[y] for y in t['candidate_intents']]]=True
    values[~mask]=-np.inf
    svm_out=svm.classes_[values.argmax(1)]
    sv=np.sort(values,axis=1);margin=sv[:,-1]-sv[:,-2]
    close(np.mean(svm_out==gold),audit[d]['svm_50k_domain_rows']['shared_top8']['reference_accuracy'])
    close(np.mean(out==gold),audit[d]['correct_50k']/n)
    for j in range(n):
        per_item.append(dict(task=d,row=j+1,mix50_top_probability=float(conf[j]),mix50_error=int(out[j]!=gold[j]),
                             svm_margin=float(margin[j]),svm_error=int(svm_out[j]!=gold[j])))
    z=audit[d];decomp.append(dict(task=d,n=n,miss=z['retrieval_misses'],wrong_pick=z['rerank_errors'],fixed=z['retrieval_top1']['gained'],broken=z['retrieval_top1']['lost']))
    ranks=[]; errs=[]; sizes=[round(q*n/100) for q in (50,80,100)]
    for arm,x,y in [('Laya',conf,out),('SVM',margin,svm_out)]:
        ix=np.argsort(-x,kind='stable');ranks.append(ix);err=(y[ix]!=gold[ix]).astype(int);errs.append(err)
        for q in range(5,101,5):
            k=round(n*q/100)
            risk.append(dict(task=d,model=arm,target_pct=q,selected=k,total=n,errors=err[:k].sum(),risk=err[:k].mean(),
                        tie_at_cutoff=int(k<n and x[ix[k-1]]==x[ix[k]])))
    rng=np.random.default_rng(20261213)
    boot=[]
    for _ in range(2000):
        weights=np.bincount(rng.integers(n,size=n),minlength=n)
        rows=[np.cumsum(np.repeat(e,weights[i]))[np.array(sizes)-1]/sizes for e,i in zip(errs,ranks)]
        boot.append(rows[0]-rows[1])
    for j,k in enumerate(sizes):
        l,h=np.quantile(np.array(boot)[:,j],[.025,.975])
        pair.append(dict(task=d,selected=k,target_pct=[50,80,100][j],risk_laya=errs[0][:k].mean(),risk_svm=errs[1][:k].mean(),
                     delta=errs[0][:k].mean()-errs[1][:k].mean(),low=l,high=h,replicates=2000))
    print(d,pair[-3:],flush=True)
write('risk_curves',risk);write('risk_contrasts',pair);write('reranking',decomp);write('risk_items',per_item)
assert len(risk)==80 and len(pair)==6 and len(per_item)==7578 and len(decomp)==2
assert not any(r['tie_at_cutoff'] for r in risk)
save('input_sha256',src)
