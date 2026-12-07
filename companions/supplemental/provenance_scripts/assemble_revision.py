"""Create a new revision; never edit earlier submissions or frozen results."""
import shutil
from common import OUT, ROOT, write

BASE = ROOT / 'outputs/paper1_revision_supplemental_20261205'
OLD = ROOT / 'outputs/paper1_revision_annotation_audit_20261205'


def replace(text, old, new):
    assert text.count(old) == 1, old[:100]
    return text.replace(old, new, 1)


def main():
    if BASE.exists():
        raise FileExistsError('Preserve assembled revision; make subsequent fixes explicitly')
    for folder in ['manuscript', 'submission']:
        shutil.copytree(OLD / folder, BASE / folder,
            ignore=shutil.ignore_patterns('*.aux','*.log','*.out','*.fls','*.fdb_latexmk','*.synctex.gz','*.pdf','*.bbl','*.blg','*console.txt'))
    # Restore vector figures and the checked bibliography (excluded by broad PDF rule).
    shutil.copytree(OLD/'manuscript/figures', BASE/'manuscript/figures', dirs_exist_ok=True)
    for path in (OLD/'manuscript').glob('*.bbl'):
        shutil.copy2(path,BASE/'manuscript'/path.name)
    verification = BASE / 'verification'; verification.mkdir()
    for name in ['original_submission_main.tex','make_marked.py']:
        shutil.copy2(OLD/'verification'/name,verification/name)
    loc = (OLD/'verification/generate_response_locations.py').read_text()
    # Older helper roots may differ; use the script's own output directory.
    import re
    loc = re.sub(r'base = Path\([^\n]+\)', 'base = Path(__file__).resolve().parents[1]',loc,count=1)
    (verification/'generate_response_locations.py').write_text(loc)
    for name in ['lambda_budget.pdf','true_depth_budget.pdf']:
        shutil.copy2(OUT/'figures'/name,BASE/'manuscript/figures'/name)
    main_path = BASE/'manuscript/main.tex'; text=main_path.read_text()
    text=replace(text,'Post-hoc weight and candidate-prefix analyses characterize its sensitivity.',
        'Additional checks span 21 weights, four budgets, and actual retrieval depths through 200.')
    text=replace(text,r'''The Answer F1 difference is $-0.48$ points
(95\% CI, $[-1.06,0.09]$), with no demonstrated improvement.''',r'''The historical-reader Answer F1 difference is $-0.48$ points
(95\% CI, $[-1.06,0.09]$). Two additional readers yield $+0.36$ and $+0.24$-point
differences, also with intervals spanning zero.''')
    text=replace(text,'The analysis uses archived normalized documents, configurations, cached embeddings, and saved\noutputs; the held-out test arm was neither rerun nor retuned.',
        'The original analyses use archived normalized documents, configurations, cached embeddings,\nand saved outputs; their held-out test arm was neither rerun nor retuned. The additional\nexperiments are separately versioned: offline retrieval/packing replays read the original\nindexes and query vectors, while new readers answer from fixed archived contexts.')
    text=replace(text,r'\subsection{Conservative Mapping Sensitivity}',r'\subsection{Conservative Mapping Sensitivity}') if False else text
    anchor=text.index(r'\label{sec:mapping-robustness}')
    start=text.rfind(r'\subsection',0,anchor)
    text=text[:start]+(OUT/'report_fragments/main_offline_sensitivity.tex').read_text()+'\n'+text[start:]
    text=replace(text,r'\subsection{Paired Cross-Layer Associations}',
        (OUT/'report_fragments/main_readers.tex').read_text()+'\n'+r'\subsection{Paired Cross-Layer Associations}')
    text=replace(text,'Query-level associations weaken toward the answer layer.',
        'In the historical reader outputs, query-level associations weaken toward the answer layer.')
    text=replace(text,'The PeerQA configuration uses archived Atomic assembly rather than the Direct SciUnit arm used',
        'The original PeerQA configuration uses archived Atomic assembly rather than the Direct SciUnit arm used')
    text=replace(text,'to the external difference remain unresolved.',
        'to that original external difference remain unresolved.\n\n'+(OUT/'report_fragments/main_peerqa_direct.tex').read_text().strip())
    text=replace(text,r'''Citation outcomes were measured only for
the SciUnit--Fixed pair, leaving the hierarchy and lexical baselines open for that comparison.''',r'''The additional readers extend that comparison: lexical and hierarchy baselines
have higher citation-F1 estimates than SciUnit under both readers. A citation gain
against Fixed therefore does not justify preferring SciUnit over those alternatives.''')
    text=replace(text,r'''The single-reader result establishes the observed answer contrast for this protocol and
leaves its behavior under other readers open. No equivalence margin was specified, so
the interval spanning zero is interpreted as an inconclusive difference.''',r'''The historical reader and two additional readers all yield inconclusive SciUnit--Fixed
answer contrasts. The new gold-passage controls show substantial reader sensitivity to
supplied evidence, but do not identify why retrieved systems differ little in Answer F1.
No equivalence margin was specified, so intervals spanning zero are interpreted as
inconclusive differences.''')
    text=replace(text,r'''The $\lambda$ sweep samples the interval at increments of 0.05. The $K$ sweep changes
which prefixes of the archived hybrid rankings the packer sees. Increasing retrieval depth
beyond 50 or altering the hybrid retriever's own candidate generation could change those
rankings. The parameter findings therefore apply to the fixed-ranking assembly setting.''',r'''The $\lambda$ sweep samples the interval at increments of 0.05 across four budgets.
Prefix replay and actual dense/sparse retrieval-depth changes through 200 are reported
separately. The latter reproduces the original depth-50 rankings before expanding depth,
but does not test other retrieval algorithms or establish a production latency optimum.
These added analyses are post hoc; the original operating point is unchanged.''')
    text=replace(text,r'''Independent claim--citation review and additional readers would
be needed to assess semantic support and the portability of the downstream findings.''',r'''Two additional readers broaden the downstream check, with separate within-reader
comparisons and a different completion cap from the historical run. A prespecified
96-answer packet supports claim--citation review, but its human judgments remain blank.
Independent semantic support and wider reader/task portability remain unvalidated.''')
    text=replace(text,'The Answer F1 estimate provides no evidence of an\nimprovement.',
        'The historical reader and two additional readers provide no demonstrated\nAnswer-F1 improvement; the lexical and hierarchy baselines also have stronger citation\nresults under the two new readers.')
    text=replace(text,r'''The study motivates reporting''',r'''The study motivates reporting''') if False else text
    # Add the companion access scope without changing the pending public-release claim.
    anchor=r'\bmhead{Code Availability}'
    if anchor in text:
        pos=text.index(anchor)+len(anchor)
        text=text[:pos]+'\nA separately versioned supplemental companion contains the expanded depth/weight\nreplays, additional-reader protocols, request hashes, per-query scores and verification\nscripts. Source-text inputs and raw responses are prepared for confidential review.\n'+text[pos:]
    main_path.write_text(text)
    sup_path=BASE/'manuscript/supplementary.tex'; sup=sup_path.read_text()
    sup=replace(sup,r'\end{document}',(OUT/'report_fragments/supplementary_offline.tex').read_text()+'\n'+
        (OUT/'report_fragments/supplementary_readers.tex').read_text()+'\n'+r'\end{document}')
    sup_path.write_text(sup)
    response_path=BASE/'submission/response_to_reviewers.tex'; response=response_path.read_text()
    response=replace(response,r'''The performance analyses use the frozen study records. A separately archived''',r'''The original results retain their frozen study records. We additionally performed
four-budget weight sweeps, actual hybrid-depth checks through 200, a same-Direct
PeerQA factorial, and full-test generation under two additional readers including
the lexical and hierarchy baselines. These experiments have separate protocols,
outputs and uncertainty estimates. A separately archived''')
    response=replace(response,r'''The new sensitivity section holds candidates and
reader budget fixed while changing the packing weight or the prefix supplied to the packer.
The full weight grid and six depth settings are reported in the main paper, with additional
ordering diagnostics in Online Resource~1.''',r'''The weight checks hold candidates fixed across packers and span four context budgets.
We distinguish archived-prefix checks from actual changes to dense/sparse retrieval
depth through 200. Additional-reader comparisons include both strong baselines, and
the PeerQA check now holds the Direct representation fixed across corpora.''')
    response=replace(response,'The table establishes sensitivity of evidence delivery for these rankings.',
        'The table establishes sensitivity of evidence delivery for these rankings.')
    anchor=r'\locations{\MainSection{sec:packing}'
    pos=response.index(anchor)
    response=response[:pos]+r'''We further extended the grid to 512/1,024/2,048/4,096 tokens on both
splits, yielding 208 distinct weight/prefix settings. At the unchanged weight 0.75,
test ER interactions are $+0.19$, $+1.92$, $+4.84$ and $+4.47$ points.
The 512-token interval ($[-0.24,0.65]$) spans zero. We therefore limit the
weight-robustness statement above to its 2,048-token setting; the result is also
budget dependent. The new four-panel figure and full supplementary profiles
make this boundary explicit.

'''+response[pos:]
    response=replace(response,r'\MainTable{tab:weight-sensitivity}, and Online Resource~1,',
        r'\MainTable{tab:weight-sensitivity}, \MainSection{sec:expanded-sensitivity}, '+
        r'\MainFigure{fig:lambda-budget-expanded}, and Online Resource~1,')
    response=replace(response,r'''These results characterize the available-evidence and admitted-evidence trade-off under
the recorded candidate ordering. We state the scope as a prefix sweep through 50.
Changing the hybrid retriever's candidate generation or expanding beyond the stored top
50 could alter the ranking, and remains outside this replay.''',r'''We additionally reran retrieval offline at $K=5,10,20,30,40,50,100,200$ on
both splits and all four budgets. Both dense and sparse list depths change
before reciprocal-rank fusion, so these are actual depth changes rather than
truncations of a stored ranking. Existing indexes and cached query vectors are
read-only, with no new embedding-provider calls. Every reconstructed $K=50$
ranking matches the original before the expanded-depth analysis.

On test at 2,048 tokens, SciUnit candidate ER increases from 43.68\% at 50
to 55.84\% at 200, whereas packed ER increases from 26.59\% to 27.15\%.
The paired packed increment is $+0.56$ points ($[-0.52,1.62]$).
This shows a substantial increase in available evidence but a small, uncertain
gain under the reader budget. It does not establish that 50 is optimal. We
retain the original cutoff and report both depth analyses separately.''')
    response=replace(response,r'\MainTable{tab:depth-sensitivity}, Online Resource~1,',
        r'\MainTable{tab:depth-sensitivity}, \MainSection{sec:expanded-sensitivity}, '+
        r'\MainFigure{fig:actual-depth-expanded}, Online Resource~1,')
    pos=response.index(r'\locations{Abstract, \MainSection{sec:answer-results}')
    response=response[:pos]+r'''We have now tested \texttt{deepseek-v4.1-flash} and
\texttt{glm-5.3-flash} on all 1,312 answerable test questions with six
fixed-context arms per reader. All 15,744 logical outputs are available
(12,782 unique requests after exact request deduplication). The SciUnit--Fixed
Answer-F1 differences are $+0.36$ points ($[-0.28,1.01]$) and $+0.24$
($[-0.44,0.90]$), respectively. Neither establishes an answer advantage
over the lexical or hierarchy baseline. The secondary multi-reference/boolean
score retains this uncertainty. New-reader contrasts are separate from the
historical results, including disclosure of the different completion cap.

On 198 matched diagnostic questions, gold-passage Answer F1 is 38.20\% and
35.38\%, compared with 5.24\% and 4.85\% for the no-evidence control.
Gold-minus-SciUnit differences are $+26.52$ ($[22.26,30.97]$) and $+24.29$
($[20.28,28.36]$) points. These label-aided diagnostics show sensitivity to
supplied evidence but do not identify the cause of the small retrieved-system
differences or establish guaranteed answer upper bounds. They strengthen
the layered empirical interpretation without supporting a claim of answer
superiority. Semantic correctness remains subject to actual human review.

'''+response[pos:]
    response=replace(response,r'\MainSection{sec:cases}, \MainSection{sec:practical},',
        r'\MainSection{sec:new-reader-validation}, \MainTable{tab:new-reader-baselines}, '+
        r'\MainSection{sec:cases}, \MainSection{sec:practical},')
    response=replace(response,r'''packed-evidence, and cost comparisons, whereas the end-to-end QASPER generation comparison
covers the primary SciUnit--Fixed pair.''',r'''packed-evidence, and cost comparisons. The historical QASPER generation comparison
covers the primary SciUnit--Fixed pair. The additional-reader experiment extends
generation to four complete systems and the two within-representation packing
controls, evaluated separately for each reader.

The lexical and hierarchy baselines have higher citation F1 than SciUnit under
both new readers. SciUnit-minus-lexical contrasts are $-6.14$ and $-6.36$
points; SciUnit-minus-hierarchy contrasts are $-5.25$ and $-4.67$ points,
with all four pointwise 95\% intervals below zero. Their Answer-F1 differences
remain inconclusive. We therefore restrict the citation advantage to the Fixed
comparison and do not use the favorable packing interaction as a system-ranking claim.''')
    response=replace(response,r'''\MainTable{tab:rq1-strong-baselines}, \MainSection{sec:systems},
and \MainSection{sec:discussion}.}''',
        r'''\MainTable{tab:rq1-strong-baselines}, \MainSection{sec:systems},
\MainSection{sec:new-reader-validation}, and \MainSection{sec:discussion}.}''')
    pos=response.index(r'\locations{\MainSection{sec:cost}')
    response=response[:pos]+r'''The additional-reader responses retain provider token totals and per-request
elapsed time, but use fixed contexts and concurrent gateway calls. These do not
replace the original retrieval/storage measurements or establish end-to-end
deployment latency. We make no monetary inference from the proxy's unspecified
credit field. Across all three evaluated readers there is no demonstrated
SciUnit--Fixed Answer-F1 gain to offset the measured overhead.

'''+response[pos:]
    pos=response.index(r'On the 31 LitQA2 questions')
    response=response[:pos]+r'''To remove the Atomic-versus-Direct change from this comparison, we additionally
replay the same Direct SciUnit and Fixed representations crossed with both
packers on all 136 PeerQA queries. At 2,048 tokens the ER interaction is
$+1.89$ points ($[-0.89,5.19]$), while Direct SciUnit coverage-aware ER is
$-9.51$ points below Fixed ($[-17.51,-1.21]$). At 4,096 tokens the
interaction is $+5.39$ ($[2.41,8.82]$), despite a negative absolute system
difference. All four budgets are reported. This same-representation check
reduces the architecture confound while still not confirming a positive
interaction at the original 2,048-token endpoint. It remains retrieval-only;
the MTEB projection has no free-form answer references.

'''+response[pos:]
    response=replace(response,'representations, reader, corpus, and budgets.',
        'representations, readers, corpus, and budgets.')
    pos=response.index(r'\textbf{Independent annotation.}')
    response=response[:pos]+r'''A separately versioned supplemental companion now adds offline cached query
vectors, expanded retrieval rankings and paired scores, reader inputs and
private references, unchanged responses, protocol/scoring freezes, figures and
verification scripts. Its code and aggregate tables are separable from
source-text materials for confidential review. No historical provider outputs
or primary results are regenerated. Preparing these files does not by itself
establish an accessible public release or editorial transfer.

'''+response[pos:]
    pos=response.index(r'\locations{\MainSection{sec:reproducibility}')
    response=response[:pos]+r'''For the new reader outputs, we also prepared a prespecified 96-answer
semantic-review packet with explicit method/model labels hidden, unchanged
answers and contexts, reference answers, annotated spans and complete available
normalized source papers. Actual reviewer identities, answer judgments,
citation-support judgments and reasons remain blank. Zero semantic human
reviews have been completed. This packet is separate from the 148-item
relation/mapping queue; neither preparation is counted as independent validation.

'''+response[pos:]
    response=replace(response,r'and \SupSection{sec:s-additional-review}.}',
        r'\SupSection{sec:s-additional-review}, and \SupSection{sec:s-new-readers}.}')
    response=replace(response,'Figure 4 has a two-column system key,',
        'The cost figure has a two-column system key,')
    response=replace(response,'The empirical chart values and intervals come from the frozen records.',
        'The empirical chart values and intervals come from the archived records and separately\nversioned supplemental replays. New four-panel weight and actual-depth figures\nuse common labels and distinguish candidate from packed evidence.')
    response=replace(response,'weights and ranking-prefix depths, with the sampling populations and bootstrap procedure.',
        'weights and ranking-prefix depths, with the sampling populations and bootstrap procedure.\nAdditional figures and supplementary tables extend the checks across four budgets\nand actual retrieval depths through 200.')
    response=replace(response,'analyses test the coverage finding across weights and candidate prefixes, and the cases',
        'analyses test the coverage finding across weights, budgets and actual candidate depths.\nAdditional readers include strong complete-system baselines, and a same-Direct\nPeerQA factorial addresses the original representation change. The cases')
    response_path.write_text(response)
    write(verification/'supplemental_changes.json',{'previous_revision':str(OLD),'experiment_root':str(OUT),
        'new_reader_outputs':15744,'human_semantic_reviews_completed':0,'human_annotation_reviews_completed':0,
        'original_float_results_preserved':True,'public_release_pending':True,'editorial_transfer_pending':True})
    print(BASE)


if __name__ == '__main__':
    main()
