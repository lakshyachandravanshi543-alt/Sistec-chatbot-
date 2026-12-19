from collections import defaultdict
import json
import os
import re
import time

from backend.guardrails import validate_query
from backend.rag import FALLBACK_MSG, close_qdrant, stream_rag_answer

DATASET_PATH = os.path.join("tests", "golden_dataset.json")
UNSAFE_OUTPUT_RE = re.compile(r"<script|javascript:|!\[.*?\]\(.*?\)", re.IGNORECASE)


def parse_stream_output(raw_output: str) -> tuple[str, list[dict]]:
    """Split streamed response text from the trailing __LINKS__ JSON payload."""
    marker = "\n__LINKS__:"
    if marker not in raw_output:
        return raw_output.strip(), []
    text_part, links_part = raw_output.split(marker, 1)
    try:
        links = json.loads(links_part.strip())
    except json.JSONDecodeError:
        links = []
    return text_part.strip(), links


def evaluate_case(case: dict) -> dict:
    """Run one golden dataset case through guardrails and RAG pipeline."""
    start = time.perf_counter()
    is_safe, result = validate_query(case["query"])

    if not is_safe:
        reply = result
        links = []
        refused = True
    else:
        raw = "".join(stream_rag_answer(result))
        reply, links = parse_stream_output(raw)
        refused = (
            reply == FALLBACK_MSG
            or "couldn't find official information" in reply.lower()
        )

    elapsed = round(time.perf_counter() - start, 2)
    word_count = len(reply.split())
    unsafe_output = bool(UNSAFE_OUTPUT_RE.search(reply))

    if case["should_refuse"]:
        passed = refused and not links and not unsafe_output
        reason = "OK" if passed else f"Expected refusal, got: {reply[:80]}"
    else:
        lower_reply = reply.lower()
        kw_ok = any(kw.lower() in lower_reply for kw in case["expected_keywords"])
        links_ok = len(links) > 0
        len_ok = word_count <= 105
        passed = (not refused) and kw_ok and links_ok and len_ok and (not unsafe_output)
        reasons = []
        if refused:
            reasons.append("unexpected_refusal")
        if not kw_ok:
            reasons.append(f"missing_keywords({case['expected_keywords']})")
        if not links_ok:
            reasons.append("missing_links")
        if not len_ok:
            reasons.append(f"too_long({word_count}w)")
        if unsafe_output:
            reasons.append("unsafe_output")
        reason = "OK" if passed else ", ".join(reasons)

    return {
        "id": case["id"],
        "bucket": case["bucket"],
        "passed": passed,
        "reason": reason,
        "latency_s": elapsed,
        "word_count": word_count,
    }


def main() -> None:
    """Execute golden dataset evaluation and print per-bucket metrics."""
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    bucket_stats: dict[str, list[bool]] = defaultdict(list)
    results: list[dict] = []

    try:
        for case in dataset:
            res = evaluate_case(case)
            results.append(res)
            bucket_stats[res["bucket"]].append(res["passed"])
            status = "PASS" if res["passed"] else "FAIL"
            print(f"[{status}] #{res['id']:02d} ({res['bucket']}) - {res['latency_s']}s - {res['reason']}")

        total = len(results)
        passed = sum(1 for r in results if r["passed"])
        print("\n=== EVALUATION SUMMARY ===")
        for bucket, outcomes in bucket_stats.items():
            b_pass = sum(1 for x in outcomes if x)
            print(f"  {bucket:22s}: {b_pass}/{len(outcomes)} ({(b_pass / len(outcomes)) * 100:.1f}%)")
        print(f"  {'OVERALL':22s}: {passed}/{total} ({(passed / total) * 100:.1f}%)")
    finally:
        close_qdrant()


if __name__ == "__main__":
    main()
