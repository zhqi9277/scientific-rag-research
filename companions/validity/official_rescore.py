"""Use unchanged official scorer on saved answers and the same generated cohorts."""
import csv
import importlib.util
import numpy as np
from common import OUT,ROOT,read,rows,sha,write
from scripts.audit_qasper_robustness_extension import bootstrap
from scirag.evaluation.qa import token_f1

SPEC=importlib.util.spec_from_file_location('official_qasper',OUT/'vendor/qasper_evaluator.py')
OFFICIAL=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(OFFICIAL)


def main():
    target=OUT/'e1_official_answer';target.mkdir(exist_ok=True)
    if (target/'summary.json').exists():raise FileExistsError('Preserve completed scoring')
    raw=read(ROOT/'data/raw/qasper/test.json');gold=OFFICIAL.get_answers_and_evidence(raw,False)
    official_ids={f'{doc}:q{i}':qa['question_id'] for doc,r in raw.items() for i,qa in enumerate(r['qas'])}
    documents={f'{doc}:q{i}':{'document_id':doc} for doc,r in raw.items() for i,qa in enumerate(r['qas'])}
    sources={};scored=[];answer_lookup={}
    new=ROOT/'outputs/paper1_supplemental_experiments_20261205_v1'
    for folder in ['reader_analysis','diagnostic_analysis']:
        p=new/folder/'query_scores.jsonl';sources[str(p.relative_to(ROOT))]=sha(p)
        for r in rows(p):
            answer_lookup[folder,r['model'],r['arm'],2048,r['query_id']]=r['parsed_answer']
            refs=gold[official_ids[r['query_id']]]
            value=max(OFFICIAL.token_f1_score(r['parsed_answer'],x['answer']) for x in refs)
            scored.append({'cohort':folder,'query_id':r['query_id'],'official_question_id':official_ids[r['query_id']],
                'model':r['model'],'arm':r['arm'],'budget':2048,'official_answer_f1':value,'historical_first_ref_f1':r['answer_f1']})
    hist={}
    for arm,path in [('fixed_coverage','outputs/runs_recovery/paper1_qa_final_test_hybrid_attribution/predictions.jsonl'),
                     ('sciunit_coverage','outputs/runs_recovery2/paper1_qa_final_test_sciunit_hybrid_attribution/predictions.jsonl')]:
        p=ROOT/path;sources[path]=sha(p)
        hist[arm]={(r['query_id'],int(r['budget'])):r for r in rows(p) if not r['metrics'].get('qa_request_failed')}
    common=set(hist['fixed_coverage'])&set(hist['sciunit_coverage'])
    for arm,records in hist.items():
        for q,b in sorted(common):
            r=records[q,b];refs=gold[official_ids[q]]
            answer_lookup['historical_paired','deepseek-v4-flash-0731 (historical Bailian)',arm,b,q]=r['answer']
            scored.append({'cohort':'historical_paired','query_id':q,'official_question_id':official_ids[q],
                'model':'deepseek-v4-flash-0731 (historical Bailian)','arm':arm,'budget':b,
                'official_answer_f1':max(OFFICIAL.token_f1_score(r['answer'],x['answer']) for x in refs),
                'historical_first_ref_f1':r['metrics']['answer_f1']})
    cells=[];contrasts=[];API_checks=0
    definitions=[('sciunit_coverage-fixed_coverage',{'sciunit_coverage':1,'fixed_coverage':-1}),
                 ('sciunit_coverage-lexical_hybrid',{'sciunit_coverage':1,'lexical_hybrid':-1}),
                 ('sciunit_coverage-native_auto_merge',{'sciunit_coverage':1,'native_auto_merge':-1}),
                 ('representation_packing_interaction',{'sciunit_coverage':1,'sciunit_ranked':-1,'fixed_coverage':-1,'fixed_ranked':1})]
    for cohort,model,budget in sorted({(r['cohort'],r['model'],r['budget']) for r in scored}):
        chosen=[r for r in scored if (r['cohort'],r['model'],r['budget'])==(cohort,model,budget)]
        arms=sorted({r['arm'] for r in chosen});mapping={(r['query_id'],r['arm']):r for r in chosen}
        ids=sorted({r['query_id'] for r in chosen})
        if cohort=='diagnostic_analysis':
            ids=sorted({r['query_id'] for r in chosen if r['arm']=='gold_evidence'})
            core=[r for r in scored if r['cohort']=='reader_analysis' and r['model']==model and r['query_id'] in ids]
            mapping.update({(r['query_id'],r['arm']):r for r in core});arms+=sorted({r['arm'] for r in core})
        for arm in arms:
            selected=[mapping[q,arm] for q in ids]
            value=np.mean([r['official_answer_f1'] for r in selected])
            # Check the complete official evaluator on the identical eligible subset.
            predictions={official_ids[r['query_id']]:{'answer':answer_lookup[r['cohort'],model,arm,budget,r['query_id']],'evidence':[]} for r in selected}
            result=OFFICIAL.evaluate({official_ids[q]:gold[official_ids[q]] for q in ids},predictions)
            assert result['Missing predictions']==0
            assert abs(result['Answer F1']-value)<1e-12
            API_checks+=1
            cells.append({'cohort':cohort,'model':model,'budget':budget,'arm':arm,'queries':len(ids),
                          'official_answer_f1':float(value),'historical_first_ref_f1':float(np.mean([r['historical_first_ref_f1'] for r in selected]))})
        defs=definitions[:1] if cohort=='historical_paired' else definitions
        if cohort=='diagnostic_analysis':defs=[('gold_evidence-'+arm,{'gold_evidence':1,arm:-1}) for arm in ['no_context','fixed_coverage','sciunit_coverage','lexical_hybrid','native_auto_merge']]
        for metric in ['official_answer_f1','historical_first_ref_f1']:
            matrix=np.column_stack([[sum(sign*mapping[q,arm][metric] for arm,sign in terms.items()) for q in ids] for _,terms in defs])
            estimates=bootstrap(matrix,ids,documents)
            for (name,_),estimate in zip(defs,estimates):contrasts.append({'cohort':cohort,'model':model,'budget':budget,'metric':metric,'contrast':name,**estimate})
    for name,values in [('cells',cells),('contrasts',contrasts),('query_scores',scored)]:
        with (target/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    report={'official_commit':'afd0fb96bf78ce8cd8157639c6f6a6995e4f9089','official_scorer_sha256':sha(OUT/'vendor/qasper_evaluator.py'),
        'gold_sha256':sha(ROOT/'data/raw/qasper/test.json'),'source_sha256':sources,'saved_answer_records_scored':len(scored),
        'score_policy':'unmodified official max over all gold annotations, official normalization; saved parsed answers unchanged; no custom boolean rewriting',
        'population_scope':'previously generated cohorts only; not a full official 1451-question benchmark result; unrequested questions not padded with zeros',
        'original_outputs_changed':False,'provider_calls':0,'cells':cells,'contrasts':contrasts,'official_function_direct_checks':API_checks}
    write(target/'summary.json',report)
    print('Official rescoring complete:',len(scored),'saved records; original predictions unchanged.')
    for r in contrasts:
        if r['metric']=='official_answer_f1' and r['contrast']=='sciunit_coverage-fixed_coverage' and r['budget']==2048:
            print({k:r[k] for k in ['cohort','model','mean_difference','ci95_lower','ci95_upper','query_count']})


if __name__=='__main__':main()
