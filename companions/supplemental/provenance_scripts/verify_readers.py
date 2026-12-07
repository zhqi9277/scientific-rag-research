"""Independent arithmetic and provenance checks of completed reader records."""
import hashlib
import json
import re
from collections import Counter
import numpy as np
from common import OUT, file_sha, jsonl, read, write
from reader_run import jobs_for, path_for, protocol, request_hash


def f1(a,b):
    x,y = re.findall(r'\w+',a.lower()),re.findall(r'\w+',b.lower())
    if not x or not y:
        return float(x==y)
    return 2 * sum((Counter(x)&Counter(y)).values()) / (len(x)+len(y))


def main():
    p=protocol(); freeze=read(OUT/'reader_formal_freeze.json')
    assert freeze['protocol_sha256']==file_sha(OUT/'reader_protocol.json')
    assert freeze['runner_sha256']==file_sha(OUT/'reader_run.py')
    analysis=read(OUT/'analysis_freeze.json')
    # The exact scoring source used for the completed run remains unchanged.
    expected=analysis.get('analysis_sha256') or analysis.get('scoring_script_sha256')
    if expected:
        assert expected==file_sha(OUT/'analyze_readers.py')
    jobs=jobs_for('formal',p)+jobs_for('diagnostics',p)
    unique={request_hash(j['request']):j for j in jobs}
    assert len(unique)==13574
    manifest={}; flag_count=0; stopped=0
    for digest,job in unique.items():
        path=path_for(job['request']); r=read(path)
        assert path.stem==digest==r['request_sha256']==request_hash(r['request'])
        assert r['request']==job['request']
        assert r['requested_model']==r['returned_model']==job['request']['model']
        assert isinstance(r['raw_response']['choices'][0]['message']['content'],str)
        assert r['raw_response']['choices'][0]['finish_reason']=='stop'
        assert r['transport_attempts'][-1]['http_status']==200
        flag_count+=bool(r['format_flags']); stopped+=1
        manifest[str(path.relative_to(OUT))]=file_sha(path)
    refs={r['query_id']:r for r in jsonl(OUT/'reader_private_references.jsonl')}
    checked_scores=0; checked_cells=0; checked_contrasts=0
    core_scores=None
    for folder in ['reader_analysis','diagnostic_analysis']:
        summary=read(OUT/folder/'summary.json'); rows=jsonl(OUT/folder/'query_scores.jsonl')
        if core_scores is None:
            core_scores=rows
        for r in rows:
            reference=refs[r['query_id']]
            assert abs(r['answer_f1']-f1(r['parsed_answer'],reference['first_reference']))<1e-12
            if r['citation_f1'] is not None:
                g,c=set(reference['gold_element_ids']),set(r['cited_element_ids'])
                value=2*len(g&c)/(len(g)+len(c)) if g or c else 0
                assert abs(value-r['citation_f1'])<1e-12
            checked_scores+=1
        # Diagnostic summary also contains the six core arms on its eligible subset.
        ids={r['query_id'] for r in rows if r['arm']=='gold_evidence'}
        all_rows=rows if folder=='reader_analysis' else rows+[r for r in core_scores if r['query_id'] in ids]
        if folder=='diagnostic_analysis':
            all_rows=[r for r in all_rows if r['query_id'] in ids]
        for c in summary['cells']:
            selected=[r for r in all_rows if r['model']==c['model'] and r['arm']==c['arm']]
            assert len(selected)==c['queries']
            for m in ['answer_f1','multireference_boolean_f1']:
                assert abs(float(np.mean([r[m] for r in selected]))-c[m])<1e-12
                checked_cells+=1
            if c['citation_f1_mapped'] is not None:
                mapped=[r['citation_f1'] for r in selected if r['mapped_gold']]
                assert abs(float(np.mean(mapped))-c['citation_f1_mapped'])<1e-12
                checked_cells+=1
        cell={(c['model'],c['arm']):c for c in summary['cells']}
        for c in summary['contrasts']:
            metric='citation_f1_mapped' if c['metric']=='citation_f1' else c['metric']
            if c['contrast']=='representation_packing_interaction':
                terms=[('sciunit_coverage',1),('sciunit_ranked',-1),('fixed_coverage',-1),('fixed_ranked',1)]
            else:
                a,b=c['contrast'].split('-');terms=[(a,1),(b,-1)]
            value=sum(sign*cell[c['model'],arm][metric] for arm,sign in terms)
            assert abs(value-c['mean_difference'])<1e-12
            assert c['ci95_lower']<=c['mean_difference']<=c['ci95_upper']
            checked_contrasts+=1
    write(OUT/'reader_response_sha256_manifest.json',manifest)
    write(OUT/'reader_verification.json',{'unique_requests_checked':len(unique),'request_model_hash_status_checks':True,
        'all_finish_stop':stopped,'unique_format_flags_retained':flag_count,'query_scores_checked':checked_scores,
        'aggregate_metric_cells_recomputed':checked_cells,'contrast_points_recomputed':checked_contrasts,
        'human_semantic_reviews_completed':0,'new_provider_calls':0})
    print('Verified 13,574 unique responses, all saved per-query primary/citation scores and aggregate contrasts.')


if __name__=='__main__':
    main()
