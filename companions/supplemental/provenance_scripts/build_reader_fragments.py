"""Render completed, frozen reader analyses into manuscript fragments."""
from common import OUT, read

NAMES = {
    'fixed_ranked': 'Fixed, ranked', 'fixed_coverage': 'Fixed, coverage',
    'sciunit_ranked': 'SciUnit, ranked', 'sciunit_coverage': 'SciUnit, coverage',
    'lexical_hybrid': 'Lexical-Similarity Hybrid', 'native_auto_merge': 'Native Auto-Merge',
    'no_context': 'No-evidence control', 'gold_evidence': 'Gold-passage control',
}


def pp(value):
    return f'{100 * value:.2f}'


def difference(row):
    return f"${100*row['mean_difference']:+.2f}$ [$ {100*row['ci95_lower']:+.2f},{100*row['ci95_upper']:+.2f}$]".replace('$ ', '$')


def main():
    core = read(OUT / 'reader_analysis/summary.json')
    diag = read(OUT / 'diagnostic_analysis/summary.json')
    fragments = OUT / 'report_fragments'
    rows = []
    for model in ['deepseek-v4.1-flash', 'glm-5.3-flash']:
        rows += [r'\multicolumn{4}{l}{\texttt{' + model + r'}} \\']
        for c in core['cells']:
            if c['model'] == model and c['arm'] in ['fixed_coverage', 'sciunit_coverage', 'lexical_hybrid', 'native_auto_merge']:
                rows += [f"{NAMES[c['arm']]} & {pp(c['answer_f1'])} & {pp(c['multireference_boolean_f1'])} & {pp(c['citation_f1_mapped'])}" + r' \\']
        rows += [r'\addlinespace']
    (fragments / 'main_readers.tex').write_text(r'''\subsection{Additional Readers and Strong Baselines}\label{sec:new-reader-validation}
We additionally evaluate \texttt{deepseek-v4.1-flash} and \texttt{glm-5.3-flash}
on all 1,312 answerable QASPER test questions at 2,048 source-payload tokens.
Each reader receives six archived contexts per question: Fixed and Direct SciUnit
crossed with ranked/coverage packing, plus Lexical-Similarity Hybrid and
Native-Hierarchy Auto-Merge. Within each representation the candidates remain
fixed across packers; the broader baseline comparison retains each system's
original candidate-generation configuration. Both readers use the unchanged
two-field prompt, temperature zero, and a 1,024-token output cap. The historical
reader used a 256-token cap, so all new contrasts are evaluated within reader
and are not pooled with historical outputs. The budget counts source payloads;
questions and citation wrappers are outside this counter. Encoded prompt lengths
can consequently differ across readers and are retained with the responses.

Table~\ref{tab:new-reader-baselines} reports the four complete systems.
The SciUnit--Fixed Answer-F1 contrasts are $+0.36$ points ($[-0.28,1.01]$)
and $+0.24$ ($[-0.44,0.90]$), respectively. The answer-level factorial
interactions are also inconclusive: $+0.44$ ($[-0.21,1.10]$) and $+0.33$
($[-0.30,0.95]$). Neither reader establishes an answer benefit over the lexical
or hierarchy baseline. A secondary score that takes the best matching reference
and normalizes leading boolean responses retains this uncertainty; it is a
scoring-sensitivity check, not the official QASPER scorer or a semantic assessment.

\begin{table}[t]
\caption{Additional readers on the full QASPER test population. All values are
percentages. Answer F1 uses the historical first-reference scorer; Multi-ref is
the secondary multi-reference/boolean-normalized score. Citation F1 is evaluated
on the 1,234 mapped questions and measures element-ID matching. Native Auto-Merge
denotes the Native-Hierarchy adaptation. Full factorial cells and paired
pointwise intervals appear in Online Resource~1.}
\label{tab:new-reader-baselines}
\centering\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrr}
\toprule
System & Answer F1 & Multi-ref & Citation F1 \\
\midrule
''' + '\n'.join(rows) + r'''
\bottomrule
\end{tabular}
\end{table}

SciUnit's citation-F1 gains over Fixed are $+3.03$ ($[2.28,3.78]$) and
$+3.60$ ($[2.86,4.37]$) points. Both lexical and hierarchy baselines have
higher citation-F1 estimates than SciUnit, with the paired pointwise intervals
entirely below zero for SciUnit-minus-baseline. Thus the attribution gain against
Fixed is not a general citation advantage. These identifier scores do not
establish that a cited passage entails an answer's claims.

On a separately preselected diagnostic sample, 198 questions have complete
gold-passage controls within the same payload cap. First-reference Answer F1
with gold passages is 38.20\% and 35.38\%, compared with 5.24\% and 4.85\%
for the no-evidence control. The gold--SciUnit gaps on these same questions
are $+26.52$ points ($[22.26,30.97]$) and $+24.29$ ($[20.28,28.36]$).
These results show substantial sensitivity to supplied evidence under this
prompt; they do not isolate whether retrieval, information redundancy, context
order, or reader use causes the small differences among retrieved systems.
Gold passages use benchmark labels and are diagnostic rather than deployable
baselines or guaranteed answer upper bounds. The no-evidence condition retains
the grounded-answer instruction and is not a general closed-book ability test.
''')
    full = []
    for model in ['deepseek-v4.1-flash', 'glm-5.3-flash']:
        full += [r'\multicolumn{5}{l}{\texttt{' + model + r'}} \\']
        for c in core['cells']:
            if c['model'] == model:
                full += [f"{NAMES[c['arm']]} & {pp(c['answer_f1'])} & {pp(c['multireference_boolean_f1'])} & {pp(c['citation_f1_mapped'])} & {c['flagged_outputs']}" + r' \\']
        full += [r'\addlinespace']
    contrast_names = {'sciunit_coverage-fixed_coverage':'SciCov--FixedCov',
        'sciunit_coverage-lexical_hybrid':'SciCov--Lexical',
        'sciunit_coverage-native_auto_merge':'SciCov--Native',
        'representation_packing_interaction':'Packing interaction'}
    contrasts = []
    for model in ['deepseek-v4.1-flash', 'glm-5.3-flash']:
        contrasts += [r'\multicolumn{4}{l}{\texttt{' + model + r'}} \\']
        for name, label in contrast_names.items():
            selected = [next(c for c in core['contrasts'] if c['model']==model and c['contrast']==name and c['metric']==m) for m in ['answer_f1','multireference_boolean_f1','citation_f1']]
            contrasts += [label+' & '+' & '.join(difference(c) for c in selected)+r' \\']
        contrasts += [r'\addlinespace']
    diagnostic = []
    for model in ['deepseek-v4.1-flash', 'glm-5.3-flash']:
        diagnostic += [r'\multicolumn{3}{l}{\texttt{' + model + r'}} \\']
        for c in diag['cells']:
            if c['model']==model and c['arm'] not in ['fixed_ranked','sciunit_ranked']:
                diagnostic += [NAMES[c['arm']]+' & '+pp(c['answer_f1'])+' & '+pp(c['multireference_boolean_f1'])+r' \\']
        diagnostic += [r'\addlinespace']
    (fragments / 'supplementary_readers.tex').write_text(r'''
\clearpage
\section{Additional Reader Evaluation}\label{sec:s-new-readers}
The additional readers are \texttt{deepseek-v4.1-flash} and
\texttt{glm-5.3-flash}; the authors confirmed these official model names and
versions on 5 December 2026. Both are accessed through the author-provided
OpenAI-compatible local gateway. Requested/returned model IDs, UTC timestamps,
request hashes, raw responses and token usage are retained. The gateway's
serving backend is not independently fingerprinted. Historical reader and
embedding records retain their original provider identities.

The source population, six arms, prompt and sampling seeds were fixed before
formal answer scoring. A 30-question technical pilot checked transport and
formatting without using outcome scores to choose settings. Its 304 identical
requests are reused. The complete evaluation has 15,744 logical outputs and
12,782 unique requests; full requests with identical model, messages and
parameters share one response across arms. All unique requests return, with
matching model IDs and no final transport failures. There are 389 unique
format-flagged responses. These are retained and scored by the historical parser
without semantic repair; Table~\ref{tab:s-new-reader-cells} counts flags for
logical outputs, so repeated requests can contribute to multiple cells.

Native-Hierarchy's merged parent payloads are reconstructed from the complete
ordered source elements rather than looked up as if they were atomic units.
All 1,082 selected merged payloads match their archived token costs. Before
answer generation, 9,872 packed ER/nDCG values are reproduced against the frozen
four-system contexts. Reference answers and evaluation labels are excluded from
core reader requests. Both readers use temperature zero and a 1,024-token output
cap, while historical generations have a 256-token cap. Comparisons are therefore
reported separately within each reader. The 2,048-token cap uses the historical
deterministic source-payload counter. The question and citation wrappers are
excluded; rendered-context counts and provider token totals remain inspectable.

Primary Answer F1 uses the historical parser and first benchmark reference.
The secondary score maximizes token F1 over all references and normalizes a
leading yes/true or no/false only against boolean references. It is not the
official QASPER scorer. Citation F1 compares mapped source-element IDs and
does not measure claim-level support. All six arms have 1,312 questions from
411 papers for answer scoring and 1,234 from 402 papers for mapped citation
scoring. Paired source-paper bootstrap intervals use 20,000 resamples and seed
20261003; sampling and request order use seed 20261205. Intervals are pointwise,
with no multiplicity-adjusted superiority or prespecified equivalence claim.

\begin{table}[!htbp]
\caption{Complete additional-reader factorial at 2,048 source-payload tokens.
Scores are percentages. Flags count logical outputs with a format deviation,
all retained in scoring.}
\label{tab:s-new-reader-cells}
\centering\small\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrr}\toprule
System & Answer F1 & Multi-ref & Citation F1 & Flags \\\midrule
'''+'\n'.join(full)+r'''
\bottomrule\end{tabular}\end{table}

\begin{table}[!htbp]
\caption{Predeclared within-reader contrasts in percentage points, with
pointwise 95\% paper-cluster intervals. SciCov denotes coverage-aware Direct
SciUnit. The interaction is (SciCov--SciRank)--(FixedCov--FixedRank).}
\label{tab:s-new-reader-contrasts}
\centering\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrr}\toprule
Contrast & Answer F1 & Multi-ref & Citation F1 \\\midrule
'''+'\n'.join(contrasts)+r'''
\bottomrule\end{tabular}\end{table}

\clearpage
\subsection{Label-Aided and No-Evidence Controls}\label{sec:s-reader-controls}
A seeded 200-question sample was fixed before new answer scoring. Two gold
contexts are missing or exceed the payload budget; the matched comparison uses
198 questions from 162 papers. The request set contains 796 logical diagnostic
outputs, including the two no-evidence-only questions, and 792 unique requests.
All return; six have format flags and remain unrepaired. These request counts
are separate from the 198-question matched analysis. The diagnostics reuse the
same question, prompt and output cap as the core evaluation. Gold passages
expose official evidence labels but never reference answers. The no-evidence
condition retains the instruction to ground answers in supplied evidence.
Consequently these controls are neither deployable systems, guaranteed answer
upper bounds, nor general parametric-knowledge tests. Citation matching on gold
passages is not interpreted as an attribution-performance result.

\begin{table}[!htbp]
\caption{Matched diagnostic questions ($n=198$). Values are percentages under
the first-reference and secondary multi-reference/boolean-normalized scores.}
\label{tab:s-new-reader-controls}
\centering\small\setlength{\tabcolsep}{6pt}
\begin{tabular}{lrr}\toprule
Condition & Answer F1 & Multi-ref \\\midrule
'''+'\n'.join(diagnostic)+r'''
\bottomrule\end{tabular}\end{table}

Gold-minus-SciUnit primary-score differences are $+26.52$ points
($[22.26,30.97]$) and $+24.29$ ($[20.28,28.36]$) for the two readers.
Gold-minus-no-evidence differences are $+32.96$ ($[28.28,37.77]$) and
$+30.53$ ($[26.42,34.64]$). These evidence interventions demonstrate sensitivity
to the supplied passages, without isolating the causes of the differences
among retrieved contexts. Query-level results and all diagnostic contrasts
under both scoring policies are included in the confidential companion archive.

\subsection{Costs and Pending Semantic Review}\label{sec:s-reader-review}
The core request records report approximately 18.23 million prompt tokens for
\texttt{deepseek-v4.1-flash} and 18.47 million for \texttt{glm-5.3-flash}; these
are sums over each model's unique core requests, including reused pilot calls.
They must not be summed with diagnostic-analysis usage, which also reads core
responses for the matched subset. Per-request elapsed times reflect concurrent
gateway calls on frozen contexts, including retries. They are reader-call
measurements, not complete-system retrieval or deployment latency comparisons.
The proxy reports a credit field with no specified currency; no monetary cost
or provider-price inference is made. Original retrieval/storage measurements
remain unchanged.

A separate 96-answer packet was prespecified from the first 12 diagnostic
questions, the four complete systems, and both readers. Its explicit method
and model labels are hidden, although text structure can reveal source clues.
It contains unchanged answers, actual contexts, references, annotated spans and
the complete available normalized papers. Human answer/support judgments,
reviewer identities and rationales are blank. No semantic review has yet been
completed. This packet is separate from the earlier 148-item relation/mapping
queue, and neither packet substitutes for independent human validation.
''')
    print('Built main and supplementary reader fragments from completed analyses.')


if __name__ == '__main__':
    main()
