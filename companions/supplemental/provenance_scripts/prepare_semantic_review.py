"""Prepare blinded answer/support review materials; never invent human labels."""
import json
import random

from common import OUT, ROOT, SEED, jsonl, read, write
from reader_run import protocol, request_for, path_for
from scirag.datasets.qasper import _read_records, _document_from_record, _evidence_texts


def main():
    target = OUT / "semantic_review"
    if (target / "review_records.json").exists():
        raise FileExistsError("Preserve human review work")
    plan = read(OUT / "human_semantic_review_plan.json")
    p = protocol()
    items = [i for i in jsonl(OUT / "reader_inputs.jsonl") if i["query_id"] in plan["query_ids"] and i["arm"] in plan["arms"]]
    entries = [(i, model) for i in items for model in p["models"]]
    assert len(entries) == 96
    assert all(path_for(request_for(i, model, p)).exists() for i, model in entries), "Wait for selected responses"
    references = {r["query_id"]: r for r in jsonl(OUT / "reader_private_references.jsonl")}
    documents, gold = {}, {}
    for record in _read_records(ROOT / "data/raw/qasper/test.json"):
        document = _document_from_record(record)
        documents[document.id] = document
        for n, qa in enumerate(record.get("qas", [])):
            gold[document.id + ":q" + str(n)] = _evidence_texts(qa)
    random.Random(SEED + 1).shuffle(entries)
    records, key = [], []
    for n, (item, model) in enumerate(entries, 1):
        rid = f"R{n:03d}"
        response_path = path_for(request_for(item, model, p))
        response = read(response_path)
        content = response["raw_response"]["choices"][0]["message"]["content"]
        reference = references[item["query_id"]]
        document = documents[item["document_id"]]
        record = {"record_id": rid, "question": item["question"], "answer": content,
                  "references": reference["all_references"], "packet": "packets/" + rid + ".txt",
                  "human_answer_judgment": None, "human_citation_judgment": None,
                  "human_reviewer_id": None, "human_rationale": None}
        records.append(record)
        key.append({"record_id": rid, "query_id": item["query_id"], "arm": item["arm"],
                    "model": model, "response_path": str(response_path.relative_to(OUT))})
        lines = ["Blinded answer and citation-support review", rid, "",
                 "Question:", item["question"], "", "Generated response (unchanged):", content, "",
                 "Benchmark reference answers:", json.dumps(reference["all_references"], ensure_ascii=False), "",
                 "Official annotated evidence spans:", "\n\n".join(gold[item["query_id"]]), "",
                 "Evidence supplied to the reader (unchanged):", item["context"], "",
                 "Complete available normalized target paper:", document.title, ""]
        for element in document.elements:
            lines += [element.id, element.text, ""]
        path = target / record["packet"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines))
    write(target / "review_records.json", records)
    write(OUT / "private_semantic_review_key.json", key)
    (target / "README.txt").write_text("""人工答案与引用支持复核

共96份回答，来自预先固定的12道题、4个完整系统和2个reader。显式方法名和
模型名在复核包中隐藏。文件名R001等是随机排列的记录号；原始文本形态仍可能
透露系统特点，因此这是显式标签盲法，不能保证完全无法推断来源。

请逐项阅读问题、回答、参考答案、实际供给证据及必要的原文。答案判断选
correct / partially_correct / incorrect / uncertain。引用判断选 supported /
partially_supported / unsupported / no_citations / uncertain。文字相似不等于事实
正确；引用ID匹配不等于真正支持对应主张。原文缺少表格、公式或信息不全时
不要猜测，填写uncertain并记录原因。

请填写真实复核者姓名、两类判断和理由，保留记录号。若安排两名独立复核者，
分别使用本包的空白副本，在各自首次判断完成前不要互看结果。实际人员、独立性
和复核范围须另行登记，不能仅凭两份文件认定完成独立双人验证。

本包人工作答字段当前均为空，不计为已完成复核。材料用于保密研究复核。
""")
    write(target / "completion_status.json", {"answer_records": 96, "human_decisions_completed": 0,
          "explicit_method_model_labels_hidden": True, "private_link_key_excluded_from_reviewer_packet": True})
    print("Prepared 96 blinded source packets; human fields remain blank.")


if __name__ == "__main__":
    main()
