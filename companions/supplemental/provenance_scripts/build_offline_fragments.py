"""Typeset completed offline results without changing frozen manuscript tables."""
import csv

from common import OUT


def table(path):
    return list(csv.DictReader(path.open()))


def ci(row, prefix="", mean="mean_difference"):
    values = [100 * float(row[prefix + key]) for key in (mean, "ci95_lower", "ci95_upper")]
    return "$" + f"{values[0]:+.2f}\\ [{values[1]:+.2f},{values[2]:+.2f}]" + "$"


def main():
    out = OUT / "report_fragments"
    out.mkdir(exist_ok=True)
    sensitivity = table(OUT / "offline_sensitivity/sensitivity_surfaces.csv")
    depth = table(OUT / "true_depth/results.csv")
    increment = table(OUT / "true_depth/incremental_vs_k50.csv")
    peer_cells = table(OUT / "peerqa_factorial/cells.csv")
    peer = table(OUT / "peerqa_factorial/contrasts.csv")
    main_sensitivity = r"""\subsection{Expanded Budget and Retrieval-Depth Checks}\label{sec:expanded-sensitivity}
The additional replay extends the 21 packing weights and six archived-candidate
prefixes to all four budgets on both splits (208 settings). The coverage
interaction depends on the budget as well as the weight
(Figure~\ref{fig:lambda-budget-expanded}). At the original weight, the 512-token
test interaction is $+0.19$ points ($[-0.24,0.65]$), compared with $+1.92$ at 1,024,
$+4.84$ at 2,048 and $+4.47$ at 4,096 tokens. Weight robustness at 2,048 tokens
therefore does not imply a detectable interaction at the smallest budget.
All curves return to zero at $\lambda=1$ by construction. Complete weight profiles
and depth contrasts appear in the supplementary extended-experiment section.

\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{figures/lambda_budget.pdf}
\caption{Additional packing-weight sensitivity across four source-payload budgets.
Curves show the Fixed--SciUnit representation-by-packing ER interaction with
candidate lists held fixed at 50. Shading denotes pointwise 95\% paper-cluster
bootstrap intervals. The dotted vertical line marks the unchanged weight 0.75.
These are post-hoc profiles, not reader-performance tuning curves.}
\label{fig:lambda-budget-expanded}
\end{figure}

We additionally change the actual hybrid retrieval depth through $K=200$.
Unlike prefix replay, each depth changes both dense and sparse lists before RRF;
the fused ordering may therefore change. All original document indexes and cached
query vectors are read-only. Every reconstructed $K=50$ ranking matches its
archived counterpart before expanding depth. On QASPER test at 2,048 tokens,
SciUnit candidate ER increases from 43.68\% at 50 to 49.10\% at 100 and 55.84\%
at 200, whereas packed ER changes from 26.59\% to 26.81\% and 27.15\%
(Figure~\ref{fig:actual-depth-expanded}).
"""
    r = next(r for r in increment if r["split"] == "test" and r["representation"] == "sciunit" and r["k"] == "200" and r["budget"] == "2048")
    main_sensitivity += "The paired packed-ER change from 50 to 200 is " + ci(r) + r" percentage points. Thus deeper retrieval supplies substantially more candidate evidence, while the estimated budgeted gain is small and uncertain. This does not establish that 50 is optimal; the original operating point remains unchanged." + "\n\n"
    main_sensitivity += r"""\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{figures/true_depth_budget.pdf}
\caption{Actual hybrid-depth sensitivity on QASPER test. Dashed lines show candidate
ER and solid lines show coverage-aware packed ER at the unchanged weight 0.75.
Both underlying retrieval lists change with $K$. The dotted line marks the
original cutoff. Curves illustrate the difference between available and admitted
evidence; they do not establish answer gains or a production latency optimum.}
\label{fig:actual-depth-expanded}
\end{figure}
"""
    (out / "main_offline_sensitivity.tex").write_text(main_sensitivity)
    main_peer = r"""A supplementary same-representation replay now holds Direct SciUnit fixed on
PeerQA and crosses both Direct SciUnit and Fixed with the two packers. At 2,048
tokens, its ER interaction is $+1.89$ points ($[-0.89,5.19]$), while the complete
Direct SciUnit system is $-9.51$ points below Fixed ($[-17.51,-1.21]$).
At 4,096 tokens the interaction is positive, $+5.39$ points ($[2.41,8.82]$),
despite a negative absolute system difference. This repeats the distinction
between a favorable packing interaction and a preferable complete system,
without confirming a positive interaction at the original 2,048-token endpoint.
The replay remains post hoc and retrieval-only; all four budgets and both packers
are reported in Online Resource~1.

"""
    (out / "main_peerqa_direct.tex").write_text(main_peer)
    supplementary = r"""\section{Additional Parameter and Corpus Checks}\label{sec:s-expanded-experiments}
These post-hoc additions preserve every original configuration, ranking and primary
result. The source-payload token counter, mapped-query populations and packing
definitions are unchanged. The 21-weight sweep and archived-prefix sweep use
840 validation questions (273 papers) and 1,234 test questions (402 papers).
Intervals use 20,000 paired source-paper cluster bootstrap resamples with seed
20261003. They are pointwise intervals without multiplicity adjustment.

"""
    for split in ("validation", "test"):
        supplementary += "\\begin{table}[htbp]\n\\centering\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
        supplementary += "\\caption{Expanded packing-weight interaction profiles on QASPER " + split + ". Values are ER interactions in percentage points [95\\% pointwise CI], with the same top-50 candidates at every weight.}\n"
        supplementary += "\\label{tab:s-lambda-budget-" + split + "}\n\\begin{tabular}{rllll}\n\\toprule\n$\\lambda$ & 512 tokens & 1,024 tokens & 2,048 tokens & 4,096 tokens \\\\\n\\midrule\n"
        for weight in range(21):
            cells = []
            for budget in (512, 1024, 2048, 4096):
                r = next(r for r in sensitivity if r["split"] == split and int(r["budget"]) == budget and r["k"] == "50" and abs(float(r["lambda"]) - weight / 20) < 1e-8)
                cells.append(ci(r, "interaction_er_"))
            supplementary += f"{weight/20:.2f} & " + " & ".join(cells) + r" \\" + "\n"
        supplementary += "\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
    supplementary += r"""\paragraph{Actual hybrid depth.}
Query vectors were recovered exclusively from the existing SQLite embedding cache,
opened read-only; document vectors, FAISS indexes and BM25 inputs are unchanged.
Both representations use exactly the same cached query vectors. The actual-depth
experiment changes each dense and sparse cutoff before RRF, while the earlier
prefix experiment changes only what the packer sees. Every $K=50$ ranking is
identical to the frozen ranking, and packed ER agrees before any deeper result is
interpreted. Each split contains eight depths crossed with four budgets. Shared
sparse-score computation is an offline optimization and is not presented as a
per-depth production runtime benchmark. All 64 depth-by-budget rows and the
paired differences from 50 are retained in the supplemental numeric records.

\begin{table}[htbp]
\centering\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Actual hybrid retrieval depth at 2,048 tokens. ER columns are percentages;
interactions are percentage points [95\% pointwise CI]. The candidate ordering may
change with depth. Native-Hierarchy retains its separate atomic top-200 input.}
\label{tab:s-actual-depth}
\begin{tabular}{llrrrrl}
\toprule
Split & $K$ & Fixed cand. & SciUnit cand. & Fixed packed & SciUnit packed & Interaction \\
\midrule
"""
    for split in ("validation", "test"):
        for r in [r for r in depth if r["split"] == split and r["budget"] == "2048"]:
            vals = [f"{100*float(r[k]):.2f}" for k in ("fixed_candidate_er", "sciunit_candidate_er", "fixed_coverage_er", "sciunit_coverage_er")]
            supplementary += ("Val." if split == "validation" else "Test") + " & " + r["k"] + " & " + " & ".join(vals) + " & " + ci(r, "interaction_er_") + r" \\" + "\n"
    supplementary += "\\bottomrule\n\\end{tabular}\n\\end{table}\n\n"
    supplementary += r"""\paragraph{Same-representation PeerQA replay.}
This additional factorial uses the archived Direct SciUnit and Fixed candidates on
the same 136 questions and 70 papers, rather than substituting Atomic assembly.
It uses no query-to-paper filter or additional labels. All 2,176 existing ER/nDCG
values for the coverage arms are reproduced before computing the new contrasts.
The task remains retrieval-only, with no free-form answer targets.

\begin{table}[htbp]
\centering\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{PeerQA with Direct SciUnit held fixed across packing policies. FR/FC are
Fixed ranked/coverage; SR/SC are SciUnit ranked/coverage. These cells are ER
percentages. Interaction and SciUnit--Fixed coverage contrasts are
percentage points [95\% pointwise CI].}
\label{tab:s-peerqa-direct-factorial}
\begin{tabular}{rrrrrll}
\toprule
Budget & FR & FC & SR & SC & Interaction & Cov. difference \\
\midrule
"""
    for budget in (512, 1024, 2048, 4096):
        vals = [f"{100*float(next(r for r in peer_cells if r['arm']==arm and int(r['budget'])==budget)['packed_er']):.2f}"
                for arm in ("fixed_ranked", "fixed_coverage", "sciunit_ranked", "sciunit_coverage")]
        effects = [ci(next(r for r in peer if int(r["budget"]) == budget and r["contrast"] == name)) for name in ("interaction_er", "coverage_delta_er")]
        supplementary += str(budget) + " & " + " & ".join(vals + effects) + r" \\" + "\n"
    supplementary += "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    (out / "supplementary_offline.tex").write_text(supplementary)
    print("Prepared main/supplement fragments from completed offline results.")


if __name__ == "__main__":
    main()
