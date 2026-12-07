"""Check complete official evaluate() parity on every reported cohort/arm."""
import csv
from common import OUT,ROOT,read,rows,write,sha
from official_rescore import OFFICIAL


def main():
    gold=OFFICIAL.get_answers_and_evidence(read(ROOT/'data/raw/qasper/test.json'),False)
    mapping={f'{doc}:q{i}':qa['question_id'] for doc,r in read(ROOT/'data/raw/qasper/test.json').items() for i,qa in enumerate(r['qas'])}
    answers={}
    for folder in ['reader_analysis','diagnostic_analysis']:
        for r in rows(ROOT/'outputs/paper1_supplemental_experiments_20261205_v1'/folder/'query_scores.jsonl'):
            answers[(r['model'],r['arm'],2048,r['query_id'])]=r['parsed_answer']
    model='deepseek-v4-flash-0731 (historical Bailian)'
    for arm,source in [('fixed_coverage','outputs/runs_recovery/paper1_qa_final_test_hybrid_attribution/predictions.jsonl'),('sciunit_coverage','outputs/runs_recovery2/paper1_qa_final_test_sciunit_hybrid_attribution/predictions.jsonl')]:
        for r in rows(ROOT/source):
            if not r['metrics'].get('qa_request_failed'):answers[(model,arm,int(r['budget']),r['query_id'])]=r['answer']
    scored=list(csv.DictReader((OUT/'e1_official_answer/query_scores.csv').open()))
    checked=0
    for cell in read(OUT/'e1_official_answer/summary.json')['cells']:
        cohort=cell['cohort'];selected=[r for r in scored if r['cohort']==cohort and r['model']==cell['model'] and r['arm']==cell['arm'] and int(r['budget'])==cell['budget']]
        if cohort=='diagnostic_analysis':
            eligible={r['query_id'] for r in scored if r['cohort']==cohort and r['arm']=='gold_evidence' and r['model']==cell['model']}
            if cell['arm'] not in ['gold_evidence','no_context']:
                selected=[r for r in scored if r['cohort']=='reader_analysis' and r['query_id'] in eligible and r['model']==cell['model'] and r['arm']==cell['arm']]
            else:selected=[r for r in selected if r['query_id'] in eligible]
        assert len(selected)==cell['queries']
        ids=[r['query_id'] for r in selected]
        predictions={mapping[q]:{'answer':answers[cell['model'],cell['arm'],cell['budget'],q],'evidence':[]} for q in ids}
        result=OFFICIAL.evaluate({mapping[q]:gold[mapping[q]] for q in ids},predictions)
        assert result['Missing predictions']==0
        assert abs(result['Answer F1']-cell['official_answer_f1'])<1e-12
        checked+=1
    provenance=read(OUT/'vendor/provenance.json');assert provenance['local_sha256']==sha(OUT/'vendor/qasper_evaluator.py')
    write(OUT/'e1_official_answer/official_api_parity.json',dict(cells_checked_with_complete_official_evaluate=checked,
        missing_predictions=0,official_scorer_byte_identity_verified=True,provider_calls=0,
        excluded_population='unrequested full-benchmark questions are not included in this parity check'))
    print('Full official evaluate() parity:',checked,'cohort/arm cells.')


if __name__=='__main__':main()
