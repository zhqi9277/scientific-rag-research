Official QASPER scoring and source-text coverage

The official scoring check uses the unmodified QASPER evaluator on 27,022
logical saved records. The source-text check verifies 97,759 payloads and
reproduces 41,272 element-ID coverage values before measuring delivered text.
The coverage metrics use token intervals and uniquely aligned highlighted spans.

Run the public replay from the repository root:
  conda run --no-capture-output -n llm-agent python companions/validity/replay_numeric.py

The replay verifies saved means and evaluator byte identity. Evaluator licence
and source provenance are in vendor/. The root SHA256SUMS covers the public
files, and the inner manifest identifies the original companion snapshot.
