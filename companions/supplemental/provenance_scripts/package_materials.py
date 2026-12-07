"""Build separate numeric/code, confidential-text, and review-packet archives."""
import json
import re
import shutil
import sqlite3
import zipfile
from pathlib import Path
from common import OUT, ROOT, file_sha, jsonl, read, write

REV=ROOT/'outputs/paper1_revision_supplemental_20261205'


def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)


def zip_tree(source,path,prefix):
    files=[p for p in sorted(source.rglob('*')) if p.is_file() and not p.is_symlink()
        and '__pycache__' not in p.parts and '.DS_Store' not in p.parts
        and not p.name.startswith('.env') and p.name != 'SHA256_MANIFEST.json' and 'node_modules' not in p.parts]
    # Fail closed if any copied text contains a credential-shaped literal.
    for p in files:
        if p.suffix in {'.json','.jsonl','.txt','.md','.py','.mjs','.yaml','.yml','.toml','.tex'}:
            assert not re.search(rb'\bsk-[A-Za-z0-9_-]{25,}',p.read_bytes()),'Credential-shaped string found; inspect privately'
    hashes={str(p.relative_to(source)):file_sha(p) for p in files}
    write(source/'SHA256_MANIFEST.json',hashes)
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files+[source/'SHA256_MANIFEST.json']:
            z.write(p,str(Path(prefix)/p.relative_to(source)))
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
    return {'path':str(path),'bytes':path.stat().st_size,'sha256':file_sha(path),'files':len(files)+1}


def main():
    release=REV/'release';release.mkdir(exist_ok=True)
    code=release/'supplement-v1';code.mkdir()
    data=code/'data';data.mkdir()
    for sub in ['offline_sensitivity','true_depth','peerqa_factorial']:
        for p in (OUT/sub).iterdir():
            if p.suffix in {'.csv','.npz','.json'} and 'cached_query_vectors' not in p.name:
                copy(p,data/sub/p.name)
    for sub in ['reader_analysis','diagnostic_analysis']:
        for name in ['summary.json','cells.csv','contrasts.csv']:
            copy(OUT/sub/name,data/sub/name)
        # Public numeric replay excludes generated/source text and request identifiers.
        keep=['query_id','document_id','arm','model','answer_f1','multireference_boolean_f1',
              'citation_f1','packed_er','mapped_gold','format_flagged','source_payload_tokens','rendered_context_tokens']
        rows=[{k:r[k] for k in keep} for r in jsonl(OUT/sub/'query_scores.jsonl')]
        (data/sub/'query_scores.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    for name in ['reader_protocol.json','reader_formal_freeze.json','analysis_freeze.json',
                 'model_identity_author_confirmation.json','human_semantic_review_plan.json',
                 'reader_verification.json','offline_verification.json']:
        copy(OUT/name,data/name)
    copy(OUT/'replay_saved_scores.py',code/'replay_saved_scores.py')
    for p in OUT.glob('*.py'):
        copy(p,code/'provenance_scripts'/p.name)
    for p in (OUT/'figures').glob('*.pdf'):
        copy(p,code/'figures'/p.name)
    (code/'README.md').write_text('''# Scientific RAG supplemental companion v1

This local review candidate accompanies the 5 December 2026 revision of
"When Does Structured Evidence Assembly Help Scientific RAG?" It supplements
the unchanged primary replay package 0.1.0-rc.4. It is not a published release
or a persistent identifier. The chosen future code home is
https://github.com/zhqi9277/slotground; paper-specific publication is pending.

## Quick offline numeric replay

Use the project's existing llm-agent conda environment (NumPy is required):

    conda run --no-capture-output -n llm-agent python replay_saved_scores.py --data-root data --output replay-checks

The output directory must be new. The replay checks all 80 reader aggregate
metric cells, 44 predeclared reader contrast points and 20,000-resample
paper-cluster intervals, 640 actual-depth metric cells and 32 PeerQA metric
cells, without network/provider calls. It preserves recorded scores and does
not validate their source annotations or semantic correctness. Sampling seed
20261205 and bootstrap seed 20261003 have different roles. Intervals are
pointwise and are not equivalence tests.

## Layout and scope

- data/: aggregate tables, numeric per-query records and archived score arrays.
  Reader text and source passages are excluded from this code/numeric bundle.
- provenance_scripts/: exact experiment/assembly helpers. These require the
  original project layout, source modules, benchmark files and archived inputs;
  they are not all standalone scripts. The confidential workspace overlay adds
  those modules and source inputs for reader rescoring, plus raw responses.
- figures/: vector weight/depth figures produced from these results.
- SHA256_MANIFEST.json: integrity for every included file.

The full contexts, raw responses and human source packets are confidential
review materials in separate archives, subject to benchmark/source licences.
A separate frozen-input archive contains four historical document indexes and
a minimal SQLite cache covering the 2,074 mapped questions (1,916 distinct
cache rows because repeated question texts share entries). It excludes
credentials, unrelated cache rows and all Paper 2 outputs. Overlay it with
the confidential workspace to rerun the original actual-depth script offline.
Use a fresh copy, renaming completed analysis directories before regeneration;
original scripts refuse to overwrite results. No provider fallback is permitted
for offline depth/weight experiments. None of these preparations establishes
that materials have been uploaded to the editor or publicly released.

The new Answer-F1 contrasts are inconclusive. Citation-ID matching is not
claim support. The 148-item annotation queue and 96-answer semantic packet
remain separate with zero new human judgments. Human decisions are never
filled by these replay scripts. Primary results, historical providers and
authorship approval status remain unchanged by this companion.
''')
    # Exact-code workspace overlay for confidential rescoring from raw responses.
    private=release/'confidential-workspace';private.mkdir()
    for p in (ROOT/'src').rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:copy(p,private/p.relative_to(ROOT))
    for name in ['audit_candidate_to_context.py','audit_qasper_robustness_extension.py']:
        copy(ROOT/'scripts'/name,private/'scripts'/name)
    (private/'scripts/__init__.py').write_text('')
    copy(ROOT/'pyproject.toml',private/'pyproject.toml')
    exp=private/'outputs'/OUT.name
    for p in OUT.rglob('*'):
        if not p.is_file() or p.is_symlink():continue
        rel=p.relative_to(OUT)
        if any(x in rel.parts for x in ['node_modules','__pycache__','verification','semantic_review']):continue
        if p.suffix in {'.png','.xlsx'} or 'console' in p.name or 'progress_' in p.name:continue
        copy(p,exp/rel)
    copy(code/'README.md',private/'README_REVIEW.md')
    (private/'README_REVIEW.md').write_text((private/'README_REVIEW.md').read_text()+'''

## Confidential workspace replay

Install this source snapshot into the existing llm-agent environment only if
its scirag package is not already available:

    conda run --no-capture-output -n llm-agent pip install -e . --no-deps

The public replay also runs directly on outputs/paper1_supplemental_experiments_20261205_v1.
To rescore raw responses, use a fresh extracted copy, rename reader_analysis
and diagnostic_analysis, then run analyze_readers.py --phase core and --phase
diagnostics via conda. This makes no API calls. reader_run.py would initiate
new calls and is not required for rescoring. The original generation runner
expects authorized credentials at a hidden prompt; no credential is provided.
''')
    copy(private/'README_REVIEW.md',private/'README.md')
    # Only the specific frozen inputs used by the new offline experiments.
    frozen=release/'offline-frozen-inputs';frozen.mkdir()
    runs=['paper1_hybrid_coverage_mmr','paper1_sciunit_hybrid_coverage_mmr',
          'paper1_final_test_hybrid_retrieval','paper1_final_test_sciunit_hybrid_retrieval']
    for run in runs:
        folder=ROOT/'outputs/runs'/run
        for name in ['config.yaml','predictions.jsonl']:copy(folder/name,frozen/'outputs/runs'/run/name)
        for p in (folder/'index').rglob('*'):
            if p.is_file() and not p.name.startswith('.'):copy(p,frozen/p.relative_to(ROOT))
    for name in ['validation.json','test.json']:copy(ROOT/'data/raw/qasper'/name,frozen/'data/raw/qasper'/name)
    peer=ROOT/'outputs/runs/paper1_peerqa_external_strong_baselines'
    copy(peer/'predictions.jsonl',frozen/peer.relative_to(ROOT)/'predictions.jsonl')
    for rep in ['fixed','sciunit']:
        p=peer/f'indexes/{rep}/dense/units.json';copy(p,frozen/p.relative_to(ROOT))
    # Extract only used cached query-vector rows. Never copy the full project cache.
    cache=frozen/'outputs/cache/bailian/embeddings.sqlite3';cache.parent.mkdir(parents=True)
    dst=sqlite3.connect(cache);dst.execute('CREATE TABLE embeddings (key TEXT PRIMARY KEY, dimension INTEGER NOT NULL, vector BLOB NOT NULL)')
    src=sqlite3.connect((ROOT/'outputs/cache/bailian/embeddings.sqlite3').resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    import yaml
    from scirag.datasets.qasper import QASPERLoader
    from scirag.embedding.bailian import BailianEmbedder
    selected={}
    for split,run in [('validation',runs[0]),('test',runs[2])]:
        cfg=yaml.safe_load((ROOT/'outputs/runs'/run/'config.yaml').read_text())
        embedder=BailianEmbedder(cache_dir=None,**{k:v for k,v in cfg['embedding'].items() if k not in ['provider','cache_dir']})
        bundle=QASPERLoader().load(ROOT/'data/raw/qasper',split)
        for q in bundle.queries:
            if q.answer in (None,'','unanswerable') or not q.gold_element_ids:continue
            key=embedder._cache_key(q.text,embedder.query_text_type,endpoint=embedder.query_endpoint,api_style=embedder.query_api_style,instruct=embedder.query_instruct)
            row=src.execute('SELECT key,dimension,vector FROM embeddings WHERE key=?',(key,)).fetchone();assert row
            selected[key]=row
    dst.executemany('INSERT INTO embeddings VALUES (?,?,?)',selected.values());dst.commit();dst.close();src.close()
    write(frozen/'cache_scope.json',{'selected_query_vector_rows':len(selected),'new_provider_calls':0,'unrelated_cache_rows_included':False})
    copy(code/'README.md',frozen/'README.md')
    archives=[]
    for folder,name in [(code,'supplement_code_numeric_v1.zip'),(private,'supplement_confidential_workspace_v1.zip'),(frozen,'supplement_frozen_inputs_v1.zip')]:
        print('Packaging '+name,flush=True);archives.append(zip_tree(folder,REV/'submission'/name,folder.name))
    # Human package contains relative links and packets; no unblinding key.
    human=release/'semantic-review';human.mkdir()
    for name in ['semantic_review.xlsx','README.txt','review_records.json','completion_status.json','workbook_checks.json']:
        copy(OUT/'semantic_review'/name,human/name)
    shutil.copytree(OUT/'semantic_review/packets',human/'packets')
    archives.append(zip_tree(human,REV/'submission/semantic_review_packet_v1.zip','semantic-review'))
    write(REV/'submission/supplement_archives.json',archives)
    print(json.dumps(archives,indent=2))


if __name__=='__main__':
    main()
