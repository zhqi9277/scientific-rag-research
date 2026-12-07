"""Measure actual source-token delivery rather than only touched element IDs."""
from collections import defaultdict
import csv
import re
import numpy as np
from common import OUT,ROOT,read,rows,sha,write
from scirag.datasets.qasper import _read_records,_document_from_record,_evidence_texts
from scirag.experiments.runner import _make_context_packer
from scirag.schemas import RetrievalResult
from scripts.audit_qasper_robustness_extension import RUNS,bootstrap,load_candidates

TOKEN=re.compile(r'\w+|[^\w\s]',re.UNICODE)
BUDGETS=[512,1024,2048,4096]


def merged(intervals):
    result=[]
    for a,b in sorted(intervals):
        if result and a<=result[-1][1]:result[-1][1]=max(result[-1][1],b)
        else:result.append([a,b])
    return result


def amount(intervals,a,b):return sum(max(0,min(b,y)-max(a,x)) for x,y in intervals)


def align_span(text,gold,elements):
    needle=[x.casefold() for x in TOKEN.findall(text)];matches=[]
    if not needle:return None
    for eid in gold:
        source=elements[eid]['tokens'];n=len(needle)
        for i in range(len(source)-n+1):
            if source[i].casefold()==needle[0] and [x.casefold() for x in source[i:i+n]]==needle:matches.append((eid,i,i+n))
    return matches[0] if len(matches)==1 else None


def main():
    target=OUT/'e2_source_coverage';target.mkdir(exist_ok=True)
    if (target/'summary.json').exists():raise FileExistsError('Preserve completed audit')
    mapping=rows(ROOT/'outputs/metrics/paper1_qasper_mapping_decisions.jsonl')
    sources={};details=[];cells=[];effects=[];unit_checks=0;frozen_checks=0;partial_units=0;unit_elements=0
    stats=[]
    for split,runs in RUNS.items():
        path=ROOT/'data/raw/qasper'/f'{split}.json';sources[str(path.relative_to(ROOT))]=sha(path)
        queries={r['query_id']:r for r in mapping if r['split']==split and r['standard_gold']}
        ids=sorted(queries);elements={};docs={};raw_spans={}
        for record in _read_records(path):
            doc=_document_from_record(record);tokens=[];doc_elements=[]
            for e in sorted(doc.elements,key=lambda e:e.order):
                ts=TOKEN.findall(e.text)
                elements[e.id]={'tokens':ts,'offset':len(tokens),'length':len(ts),'object':e};tokens+=ts;doc_elements.append(e.id)
            docs[doc.id]={'tokens':tokens,'elements':doc_elements}
            for i,qa in enumerate(record['qas']):raw_spans[f'{doc.id}:q{i}']=_evidence_texts(qa)
        alignments={}
        for qid in ids:
            refs=raw_spans[qid];aligned=[align_span(s,queries[qid]['standard_gold'],elements) for s in refs]
            alignments[qid]=aligned
        configurations=[('fixed',runs['fixed']),('sciunit',runs['sciunit'])]
        if split=='test':configurations += [('fixed_dense','paper1_final_test_fixed_dense_retrieval'),
            ('parent_child','paper1_final_test_parent_child_hybrid_retrieval'),('section','paper1_final_test_section_hybrid_retrieval'),
            ('lexical','paper1_final_test_semantic_hybrid_retrieval'),('native','paper1_final_test_hierarchical_auto_merge_retrieval')]
        split_rows=[]
        for rep,run in configurations:
            folder=ROOT/'outputs/runs'/run;path=folder/'index/dense/units.json'
            if rep=='fixed_dense':path=folder/'index/units.json'
            units=read(path)
            sources[str(path.relative_to(ROOT))]=sha(path);sources[str((folder/'predictions.jsonl').relative_to(ROOT))]=sha(folder/'predictions.jsonl')
            unit_map={u['id']:u for u in units};unit_intervals={}
            for u in units:
                doc=docs[u['document_id']];actual=TOKEN.findall(u['text']);meta=u['metadata'];method=meta.get('method')
                coverage={}
                if method in ['fixed','parent_child']:
                    parent=meta.get('parent_unit_id',u['id']);index=int(parent.rsplit(':',1)[1]);size=meta['chunk_size'];start=index*size;end=start+len(actual)
                    assert actual==doc['tokens'][start:end],('fixed source-position mismatch',run,u['id'])
                    expected=[]
                    for eid in u['element_ids']:
                        e=elements[eid];a=max(start,e['offset'])-e['offset'];b=min(end,e['offset']+e['length'])-e['offset']
                        assert b>a,(u['id'],eid);coverage[eid]=[(a,b)];expected.append(eid)
                        partial_units+=int(b-a<e['length']);unit_elements+=1
                else:
                    expected=[t for eid in u['element_ids'] for t in elements[eid]['tokens']]
                    assert actual==expected,('full-element payload mismatch',run,u['id'])
                    coverage={eid:[(0,elements[eid]['length'])] for eid in u['element_ids']}
                    unit_elements+=len(coverage)
                unit_intervals[u['id']]=coverage;unit_checks+=1
            candidates=load_candidates(folder/'predictions.jsonl');assert set(ids)<=set(candidates)
            raw_candidates={r['query_id']:r['results'] for r in rows(folder/'predictions.jsonl') if int(r['budget'])==2048}
            policies=['ranked','coverage_mmr'] if rep in ['fixed','sciunit'] else ['hierarchical_auto_merge' if rep=='native' else 'coverage_mmr']
            for budget in BUDGETS:
                for policy in policies:
                    packer=_make_context_packer({'method':policy,'relevance_weight':.75},budget,{k:e['object'] for k,e in elements.items()})
                    arm=rep+'_'+('ranked' if policy=='ranked' else 'coverage')
                    for qid in ids:
                        row=candidates[qid];packed=packer.pack([RetrievalResult.model_validate(v) for v in raw_candidates[qid]]);gold=set(queries[qid]['standard_gold'])
                        covered=defaultdict(list);membership=set()
                        for selected in packed.results:
                            membership.update(selected.element_ids)
                            if selected.unit_id in unit_intervals:intervals=unit_intervals[selected.unit_id]
                            else:
                                assert selected.unit_id.startswith('hierarchy:'),selected.unit_id
                                intervals={eid:[(0,elements[eid]['length'])] for eid in selected.element_ids}
                                assert sum(elements[eid]['length'] for eid in selected.element_ids)==selected.token_count
                            for eid,spans in intervals.items():
                                if eid in gold:covered[eid].extend(spans)
                        covered={eid:merged(spans) for eid,spans in covered.items()}
                        fractions=[amount(covered.get(eid,[]),0,elements[eid]['length'])/elements[eid]['length'] for eid in gold]
                        legacy=len(gold&membership)/len(gold);fraction=float(np.mean(fractions));full=sum(x==1 for x in fractions)/len(gold)
                        assert full<=fraction+1e-12<=legacy+1e-12
                        if policy!='ranked':
                            assert abs(legacy-row['stored'][budget]['evidence_recall'])<1e-12,(split,rep,qid,budget)
                            frozen_checks+=1
                        aligned=alignments[qid];complete=bool(aligned) and all(x is not None for x in aligned)
                        span_full=span_fraction=None
                        if complete:
                            vals=[amount(covered.get(eid,[]),a,b)/(b-a) for eid,a,b in aligned]
                            span_fraction=float(np.mean(vals));span_full=sum(x==1 for x in vals)/len(vals)
                        split_rows.append({'split':split,'query_id':qid,'document_id':queries[qid]['document_id'],'arm':arm,'budget':budget,
                            'legacy_any_touched_id_er':legacy,'source_token_fraction_er':fraction,'source_full_element_er':full,
                            'all_highlighted_spans_exactly_align':complete,'raw_highlighted_spans':len(aligned),'aligned_highlighted_spans':sum(x is not None for x in aligned),
                            'full_highlighted_span_er':span_full,'fraction_highlighted_span_er':span_fraction})
            print(split,rep,'complete',flush=True)
        index={(r['query_id'],r['arm'],r['budget']):r for r in split_rows}
        for budget in BUDGETS:
            for metric in ['legacy_any_touched_id_er','source_token_fraction_er','source_full_element_er','full_highlighted_span_er','fraction_highlighted_span_er']:
                eligible=[q for q in ids if index[q,'fixed_ranked',budget][metric] is not None]
                definitions=[('representation_packing_interaction',{'sciunit_coverage':1,'sciunit_ranked':-1,'fixed_coverage':-1,'fixed_ranked':1}),
                    ('sciunit_coverage-fixed_coverage',{'sciunit_coverage':1,'fixed_coverage':-1})]
                values=np.column_stack([[sum(sign*index[q,arm,budget][metric] for arm,sign in terms.items()) for q in eligible] for _,terms in definitions])
                estimates=bootstrap(values,eligible,queries)
                for (name,_),estimate in zip(definitions,estimates):effects.append(dict(split=split,budget=budget,metric=metric,contrast=name,**estimate))
                for arm in sorted({r['arm'] for r in split_rows}):
                    vals=[index[q,arm,budget][metric] for q in eligible]
                    cells.append(dict(split=split,budget=budget,metric=metric,arm=arm,queries=len(eligible),mean=float(np.mean(vals))))
        stats.append(dict(split=split,mapped_queries=len(ids),raw_highlighted_spans=sum(len(alignments[q]) for q in ids),
            exact_unique_aligned_spans=sum(x is not None for q in ids for x in alignments[q]),
            complete_span_queries=sum(bool(alignments[q]) and all(x is not None for x in alignments[q]) for q in ids)))
        details+=split_rows
    for name,data in [('cells',cells),('contrasts',effects),('query_scores',details)]:
        with (target/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    write(target/'summary.json',dict(source_sha256=sources,unit_payloads_verified_against_source_tokens=unit_checks,
        unit_element_memberships=unit_elements,partial_fixed_or_parent_unit_element_memberships=partial_units,
        legacy_frozen_query_metrics_reproduced=frozen_checks,span_alignment=stats,provider_calls=0,
        metrics='legacy any-touched element IDs versus mean source-token fraction and fully delivered source elements; highlighted spans use complete-exact-alignment query subsets only',
        strict_full_element_is_not_required_for_semantic_answering=True,original_results_replaced=False))
    print('Source coverage audit complete.')
    for r in effects:
        if r['budget']==2048 and r['contrast']=='representation_packing_interaction':print(r)


if __name__=='__main__':main()
