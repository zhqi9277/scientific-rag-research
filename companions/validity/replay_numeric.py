"""Verify saved official-answer and source-coverage means without private inputs or APIs."""
import csv
import hashlib
import json
import math
from pathlib import Path

BASE=Path(__file__).resolve().parent
def read_rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def main():
    scores=read_rows(BASE/'e1_official_answer/query_scores.csv')
    cells=json.loads((BASE/'e1_official_answer/summary.json').read_text())['cells']
    for cell in cells:
        chosen=[r for r in scores if r['cohort']==cell['cohort'] and r['model']==cell['model'] and r['arm']==cell['arm'] and int(r['budget'])==cell['budget']]
        if cell['cohort']=='diagnostic_analysis':
            ids={r['query_id'] for r in scores if r['cohort']=='diagnostic_analysis' and r['arm']=='gold_evidence' and r['model']==cell['model']}
            if cell['arm'] not in ['gold_evidence','no_context']:
                chosen=[r for r in scores if r['cohort']=='reader_analysis' and r['model']==cell['model'] and r['arm']==cell['arm'] and r['query_id'] in ids]
            else:chosen=[r for r in chosen if r['query_id'] in ids]
        assert len(chosen)==cell['queries'],cell
        for key,target in [('official_answer_f1','official_answer_f1'),('historical_first_ref_f1','historical_first_ref_f1')]:
            mean=sum(float(r[key]) for r in chosen)/len(chosen)
            assert abs(mean-cell[target])<1e-12,(cell,mean)
    source=read_rows(BASE/'e2_source_coverage/query_scores.csv')
    coverage=read_rows(BASE/'e2_source_coverage/cells.csv')
    for cell in coverage:
        values=[]
        for r in source:
            if (r['split'],r['budget'],r['arm'])!=(cell['split'],cell['budget'],cell['arm']):continue
            try:value=float(r[cell['metric']])
            except (ValueError,TypeError):continue
            if math.isfinite(value):values.append(value)
        assert len(values)==int(cell['queries']),(cell,len(values))
        assert abs(sum(values)/len(values)-float(cell['mean']))<1e-12,cell
    vendor=json.loads((BASE/'vendor/provenance.json').read_text())
    assert hashlib.sha256((BASE/'vendor/qasper_evaluator.py').read_bytes()).hexdigest()==vendor['local_sha256']
    print(json.dumps({'official_answer_cohort_arm_cells':len(cells),'source_coverage_cells':len(coverage),'official_scorer_byte_identity_verified':True,'provider_calls':0,'scope':'saved means and scorer identity; not fresh inference, raw-answer rescoring, CI recomputation or annotation validation'}))
if __name__=='__main__':main()
