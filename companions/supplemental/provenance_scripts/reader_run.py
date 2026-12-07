"""Resumable, request-deduplicated supplemental readers through the authorized proxy."""
import argparse
import getpass
import http.client
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

from common import OUT, ROOT, SEED, file_sha, jsonl, read, sha, write
from scirag.evaluation.qa import parse_attribution_response


def protocol():
    p = read(OUT / "reader_protocol.json")
    for name, expected in p["inputs_sha256"].items():
        assert file_sha(OUT / name) == expected, name
    return p


def request_for(item, model, p):
    return {"model": model, "temperature": p["temperature"], "max_tokens": p["max_tokens"],
            "messages": [{"role": "system", "content": p["system_prompt"]},
                         {"role": "user", "content": f"Evidence:\n{item['context']}\n\nQuestion: {item['question']}"}]}


def request_hash(request):
    return sha(json.dumps(request, ensure_ascii=False, sort_keys=True).encode())


def path_for(request):
    return OUT / "reader_responses" / request["model"] / (request_hash(request) + ".json")


def jobs_for(phase, p):
    rows = jsonl(OUT / ("diagnostic_inputs.jsonl" if phase == "diagnostics" else "reader_inputs.jsonl"))
    rows = [r for r in rows if "item_id" in r and (phase != "pilot" or r.get("pilot"))]
    jobs = {}
    for row in rows:
        for model in p["models"]:
            request = request_for(row, model, p)
            key = request_hash(request)
            job = jobs.setdefault(key, {"request": request, "logical_items": [], "citation_labels": list(row["citation_map"])})
            job["logical_items"].append(row["item_id"])
    ordered = list(jobs.values())
    random.Random(SEED).shuffle(ordered)
    return ordered


def flags(content, choice, payload, request, allowed):
    result = []
    if not isinstance(content, str) or not content.strip():
        return ["empty_or_nontext_content"]
    if not content.lstrip().lower().startswith("answer:"):
        result.append("missing_answer_prefix")
    if "citations:" not in content.lower():
        result.append("missing_citation_marker")
    parsed = parse_attribution_response(content)
    if set(parsed.citation_labels) - set(allowed):
        result.append("unknown_citation_label")
    if choice.get("finish_reason") != "stop":
        result.append("nonstop_finish")
    if payload.get("model") != request["model"]:
        result.append("returned_model_mismatch")
    return result


def run(phase, workers):
    from dotenv import dotenv_values
    p = protocol()
    env = dotenv_values(ROOT / ".env")
    assert all(env.get(k) for k in ("TAOTOKEN_API_KEY", "TAOTOKEN_BASEURL", "TAOTOKEN_CHAT_MODEL"))
    if phase != "pilot":
        frozen = read(OUT / "reader_formal_freeze.json")
        assert frozen["protocol_sha256"] == file_sha(OUT / "reader_protocol.json")
        assert frozen["runner_sha256"] == file_sha(OUT / "reader_run.py")
    key = getpass.getpass("API key (hidden): ")
    jobs = jobs_for(phase, p)
    start = datetime.now(UTC).isoformat()
    outcomes, stop, lock = [], threading.Event(), threading.Lock()
    failed = 0
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    log = OUT / f"reader_{phase}_progress_{stamp}.jsonl"

    def one(job):
        nonlocal failed
        request = job["request"]
        path = path_for(request)
        if path.exists():
            result = read(path)
            assert result["request_sha256"] == request_hash(request)
            return {"cached": True, "model": request["model"], "format_flags": result["format_flags"]}
        if stop.is_set():
            return {"not_called_after_transport_stop": True}
        attempts, payload = [], None
        tick = time.monotonic()
        for n in range(3):
            connection = http.client.HTTPConnection("localhost", 5173, timeout=120)
            try:
                connection.request("POST", "/v1/chat/completions", body=json.dumps(request, ensure_ascii=False).encode(),
                                   headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
                response = connection.getresponse()
                raw = response.read().decode("utf-8", errors="replace").replace(key, "[REDACTED]")
                try:
                    candidate = json.loads(raw)
                except ValueError:
                    candidate = {"non_json_body": raw[:800]}
                attempts.append({"attempt": n + 1, "http_status": response.status,
                                 "request_id": response.getheader("x-request-id"),
                                 "error": candidate.get("error") if isinstance(candidate, dict) else "non-object"})
                if response.status == 200 and isinstance(candidate, dict) and candidate.get("choices"):
                    payload = candidate
                    break
                if response.status not in {408, 429, 500, 502, 503, 504}:
                    break
            except (OSError, http.client.HTTPException) as exc:
                attempts.append({"attempt": n + 1, "error_type": type(exc).__name__,
                                 "detail": str(exc).replace(key, "[REDACTED]")[:400]})
            finally:
                connection.close()
            if n < 2:
                time.sleep(min(10 * (n + 1), 30))
        if payload is None:
            with lock:
                failed += 1
                if failed >= 10:
                    stop.set()
            return {"transport_failure": True, "model": request["model"], "request_sha256": request_hash(request), "attempts": attempts}
        choice = payload["choices"][0]
        content = choice.get("message", {}).get("content")
        result = {"request_sha256": request_hash(request), "requested_model": request["model"],
                  "returned_model": payload.get("model"), "phase_first_called": phase,
                  "timestamp_utc": datetime.now(UTC).isoformat(), "workers": workers,
                  "route_identity": p["route_identity"], "request": request, "raw_response": payload,
                  "transport_attempts": attempts, "elapsed_seconds": time.monotonic() - tick,
                  "format_flags": flags(content, choice, payload, request, job["citation_labels"]),
                  "model_gold_answers_visible": False if phase != "diagnostics" else "gold control source passages intentionally visible; reference answers hidden"}
        write(path, result)
        return {"model": request["model"], "format_flags": result["format_flags"],
                "seconds": round(result["elapsed_seconds"], 2), "tokens": payload.get("usage", {}).get("total_tokens")}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for number, future in enumerate(as_completed(futures), 1):
            result = future.result()
            outcomes.append(result)
            with log.open("a") as handle:
                handle.write(json.dumps({"completed": number, "total": len(jobs), **result}, ensure_ascii=False) + "\n")
            if number % 25 == 0 or number == len(jobs) or result.get("transport_failure"):
                print(json.dumps({"phase": phase, "completed": number, "unique_requests": len(jobs),
                                  "cached_so_far": sum(o.get("cached", False) for o in outcomes),
                                  "transport_failures": failed, "last_model": result.get("model")}), flush=True)
    report = {"phase": phase, "started_utc": start, "finished_utc": datetime.now(UTC).isoformat(),
              "unique_requests": len(jobs), "cached": sum(o.get("cached", False) for o in outcomes),
              "transport_failures": failed, "not_called": sum(o.get("not_called_after_transport_stop", False) for o in outcomes),
              "flagged_responses": sum(bool(o.get("format_flags")) for o in outcomes),
              "workers": workers, "protocol_sha256": file_sha(OUT / "reader_protocol.json")}
    write(OUT / f"reader_{phase}_run_{stamp}.json", report)
    print(json.dumps(report), flush=True)


def freeze():
    if (OUT / "reader_formal_freeze.json").exists():
        raise FileExistsError("Formal experiment already frozen")
    p = protocol()
    jobs = jobs_for("pilot", p)
    results = [read(path_for(job["request"])) for job in jobs]
    assert all(r["requested_model"] == r["returned_model"] for r in results)
    assert all(isinstance(r["raw_response"]["choices"][0]["message"].get("content"), str) for r in results)
    report = {"frozen_utc": datetime.now(UTC).isoformat(), "protocol_sha256": file_sha(OUT / "reader_protocol.json"),
              "runner_sha256": file_sha(OUT / "reader_run.py"),
              "pilot_unique_responses": len(results), "pilot_logical_judgments": p["pilot_judgments"],
              "pilot_flagged": sum(bool(r["format_flags"]) for r in results),
              "retained_format_failures_not_semantically_repaired": True,
              "core_logical_judgments": p["core_judgments"],
              "pilot_response_hashes": {str(path_for(j["request"]).relative_to(OUT)): file_sha(path_for(j["request"])) for j in jobs},
              "pilot_review": "Transport and parsing checked; output format flags retained as observations. No outcome-based method or sample selection. Pilot reused only under identical request hashes."}
    write(OUT / "reader_formal_freeze.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "pilot_response_hashes"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "freeze"))
    parser.add_argument("--phase", choices=("pilot", "formal", "diagnostics"), default="pilot")
    parser.add_argument("--workers", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    freeze() if args.action == "freeze" else run(args.phase, args.workers)
