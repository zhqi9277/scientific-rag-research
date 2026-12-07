"""Portable offline replay of saved numeric scores; stdlib + NumPy only.

This script never generates answers or writes into the recorded inputs.
Use --data-root <supplement-root> --output <new-directory>.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def cluster_interval(values, ids, documents):
    clusters=sorted({documents[q] for q in ids}); lookup={d:i for i,d in enumerate(clusters)}
    sums=np.zeros((len(clusters),values.shape[1])); counts=np.zeros(len(clusters))
    for i,q in enumerate(ids):
        n=lookup[documents[q]];sums[n]+=values[i];counts[n]+=1
    rng=np.random.default_rng(20261003);replicates=[]
    for _ in range(20):
        w=rng.multinomial(len(clusters),np.full(len(clusters),1/len(clusters)),size=1000)
        replicates.append((w@sums)/(w@counts)[:,None])
    low,high=np.quantile(np.concatenate(replicates),[.025,.975],axis=0)
    return [dict(mean_difference=float(values[:,j].mean()),ci95_lower=float(low[j]),ci95_upper=float(high[j])) for j in range(values.shape[1])]


def main(root,output):
    if output.exists():
        raise FileExistsError('Choose a new replay output directory')
    core=load_rows(root/'reader_analysis/query_scores.jsonl')
    diagnostic=load_rows(root/'diagnostic_analysis/query_scores.jsonl')
    cell_checks=contrast_checks=depth_checks=peer_checks=0
    contrasts_saved=[]
    for name,rows in [('reader_analysis',core),('diagnostic_analysis',diagnostic)]:
        summary=json.loads((root/name/'summary.json').read_text())
        if name=='diagnostic_analysis':
            eligible={r['query_id'] for r in diagnostic if r['arm']=='gold_evidence'}
            rows=[r for r in diagnostic+core if r['query_id'] in eligible]
        scores={(r['query_id'],r['model'],r['arm']):r for r in rows}
        by_query={r['query_id']:r['document_id'] for r in rows}
        for c in summary['cells']:
            selected=[r for r in rows if r['model']==c['model'] and r['arm']==c['arm']]
            assert len(selected)==c['queries']
            for metric in ['answer_f1','multireference_boolean_f1','citation_f1_mapped']:
                field='citation_f1' if metric=='citation_f1_mapped' else metric
                if c[metric] is None:continue
                vals=[r[field] for r in selected if r[field] is not None]
                assert abs(np.mean(vals)-c[metric])<1e-12
                cell_checks+=1
        for model in sorted({c['model'] for c in summary['cells']}):
            for metric in ['answer_f1','multireference_boolean_f1','citation_f1']:
                contrasts=[c for c in summary['contrasts'] if c['model']==model and c['metric']==metric]
                if not contrasts:continue
                ids=sorted(q for q in by_query if metric!='citation_f1' or scores[q,model,'fixed_coverage']['mapped_gold'])
                definitions=[]
                for c in contrasts:
                    if c['contrast']=='representation_packing_interaction':
                        terms=[('sciunit_coverage',1),('sciunit_ranked',-1),('fixed_coverage',-1),('fixed_ranked',1)]
                    else:
                        a,b=c['contrast'].split('-');terms=[(a,1),(b,-1)]
                    definitions.append(terms)
                values=np.column_stack([[sum(sign*scores[q,model,arm][metric] for arm,sign in terms) for q in ids] for terms in definitions])
                estimates=cluster_interval(values,ids,by_query)
                for c,e in zip(contrasts,estimates):
                    assert all(abs(c[k]-e[k])<1e-12 for k in e),(name,model,metric,c['contrast'])
                    contrasts_saved.append(dict(analysis=name,model=model,metric=metric,contrast=c['contrast'],**e));contrast_checks+=1
    # Recompute actual-depth aggregate metrics from recorded per-query arrays.
    depths=list(csv.DictReader((root/'true_depth/results.csv').open()))
    for split in ['validation','test']:
        for rep in ['fixed','sciunit']:
            array=np.load(root/'true_depth'/f'{split}_{rep}_scores.npz')['values']
            for a,k in enumerate([5,10,20,30,40,50,100,200]):
                for b,budget in enumerate([512,1024,2048,4096]):
                    expected=next(r for r in depths if r['split']==split and int(r['k'])==k and int(r['budget'])==budget)
                    for col,metric in enumerate(['ranked_er','coverage_er','ranked_ndcg','coverage_ndcg','candidate_er']):
                        assert abs(array[:,a,b,col].mean()-float(expected[rep+'_'+metric]))<1e-12
                        depth_checks+=1
    peer=list(csv.DictReader((root/'peerqa_factorial/query_scores.csv').open()))
    for c in csv.DictReader((root/'peerqa_factorial/cells.csv').open()):
        selected=[r for r in peer if r['budget']==c['budget'] and r['arm']==c['arm']]
        for metric in ['packed_er','packed_ndcg']:
            assert abs(np.mean([float(r[metric]) for r in selected])-float(c[metric]))<1e-12
            peer_checks+=1
    output.mkdir(parents=True)
    (output/'recomputed_reader_contrasts.json').write_text(json.dumps(contrasts_saved,indent=2)+'\n')
    report={'reader_aggregate_cells':cell_checks,'reader_contrast_points_and_intervals':contrast_checks,
        'depth_aggregate_cells':depth_checks,'peerqa_cells':peer_checks,'provider_calls':0,
        'scope':'replays numeric scoring/aggregation; does not validate labels or semantic correctness'}
    (output/'replay_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.data_root,a.output)
