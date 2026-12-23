"""
Evaluation script for the Payment Policy RAG Assistant.

Reads `questions.csv` with headers:
    question,expected_source_file,expected_phrase,answerable

Compares two chunk sizes (default: 400 chars vs 1000 chars) on:
- Retrieval hit@3 (for answerable=yes rows)
- Correct "not found" rate (for answerable=no rows)
- Latency (retrieval, LLM, and total seconds)
- Token use (prompt, completion, and total tokens from the Groq API)

Saves outputs to `results/`:
- results/eval_summary.csv
- results/eval_summary.json
- results/eval_answers_for_grading.csv  (includes blank `human_grade` and `notes` columns)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd

from rag_pipeline import (
    DEFAULT_DOCS_DIR,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GROQ_MODEL,
    answer_question,
    build_index,
    get_api_key,
    load_embedder,
)

REQUIRED_COLUMNS = ["question", "expected_source_file", "expected_phrase", "answerable"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate two chunk sizes on questions.csv.")
    parser.add_argument("--questions", default="questions.csv", help="Path to questions CSV file.")
    parser.add_argument("--docs", default=DEFAULT_DOCS_DIR, help="Path to policy documents folder.")
    parser.add_argument("--output-dir", default="results", help="Folder to save evaluation outputs.")
    parser.add_argument("--small-chunk", type=int, default=400, help="First chunk size (characters).")
    parser.add_argument("--small-overlap", type=int, default=80, help="First chunk overlap (characters).")
    parser.add_argument("--large-chunk", type=int, default=1000, help="Second chunk size (characters).")
    parser.add_argument("--large-overlap", type=int, default=200, help="Second chunk overlap (characters).")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve (hit@k).")
    parser.add_argument("--model", default=DEFAULT_GROQ_MODEL, help="Groq LLM model name.")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL, help="Hugging Face embedding model.")
    parser.add_argument("--min-score", type=float, default=0.0, help="Optional FAISS cosine score floor (0 disables).")
    parser.add_argument(
        "--delay",
        type=float,
        default=6.5,
        help="Seconds to pause between Groq API calls (helps stay within free-tier ~10 RPM limit).",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run only FAISS retrieval (no LLM API key needed). LLM metrics will be marked N/A.",
    )
    return parser.parse_args()


def load_questions(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Questions file not found: {csv_path.resolve()}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"{csv_path} is empty. Expected headers: {','.join(REQUIRED_COLUMNS)}")

        normalized_fields = [c.strip() for c in reader.fieldnames]
        missing = [c for c in REQUIRED_COLUMNS if c not in normalized_fields]
        if missing:
            raise ValueError(
                f"{csv_path} is missing required column(s): {missing}. "
                f"Expected headers: {','.join(REQUIRED_COLUMNS)}"
            )

        rows: List[Dict[str, str]] = []
        for raw_row in reader:
            row = {k.strip(): (v.strip() if v is not None else "") for k, v in raw_row.items() if k}
            if not row.get("question"):
                continue
            ans_flag = row.get("answerable", "").lower()
            if ans_flag not in ("yes", "no"):
                raise ValueError(
                    f"Invalid 'answerable' value '{row.get('answerable')}' for question: "
                    f"'{row.get('question')}'. Use 'yes' or 'no'."
                )
            row["answerable"] = ans_flag
            rows.append(row)

    return rows


def check_hit_at_k(retrieved, expected_source: str, expected_phrase: str) -> tuple[bool, bool]:
    """
    Returns (source_hit, full_hit):
    - source_hit: True if any retrieved chunk comes from expected_source_file (case-insensitive basename).
    - full_hit: True if a retrieved chunk matches expected_source_file (if provided) AND contains
      expected_phrase (case-insensitive, if provided).
    """
    exp_src = Path(expected_source).name.lower() if expected_source else ""
    exp_phr = expected_phrase.strip().lower()

    source_hit = False
    full_hit = False
    for item in retrieved:
        src_match = (not exp_src) or (item.chunk.source_file.lower() == exp_src)
        phr_match = (not exp_phr) or (exp_phr in item.chunk.text.lower())
        if src_match and exp_src:
            source_hit = True
        if src_match and phr_match:
            full_hit = True

    return source_hit, full_hit


def evaluate_chunk_config(
    label: str,
    chunk_size: int,
    chunk_overlap: int,
    questions: List[Dict[str, str]],
    docs_dir: str,
    embedder,
    args: argparse.Namespace,
    api_key: str | None,
) -> tuple[Dict, List[Dict]]:
    print(f"\n=== Building index: {label} (chunk_size={chunk_size}, overlap={chunk_overlap}) ===")
    t_build = time.perf_counter()
    rag_index = build_index(
        docs_dir=docs_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model=args.embedding_model,
        embedder=embedder,
    )
    build_s = time.perf_counter() - t_build
    print(f"Indexed {len(rag_index.docs)} docs into {len(rag_index.chunks)} chunks in {build_s:.2f}s.")

    detail_rows: List[Dict] = []
    for i, qrow in enumerate(questions, start=1):
        question = qrow["question"]
        exp_src = qrow["expected_source_file"]
        exp_phr = qrow["expected_phrase"]
        answerable = qrow["answerable"]

        print(f"  [{i}/{len(questions)}] ({answerable}) {question[:70]}")

        if args.retrieval_only:
            retrieved, ret_s = rag_index.retrieve(question, top_k=args.top_k)
            llm_s = 0.0
            total_s = ret_s
            answer = "[skipped: --retrieval-only]"
            pred_nf = None
            prompt_tok = 0
            comp_tok = 0
            total_tok = 0
        else:
            if i > 1 and args.delay > 0:
                time.sleep(args.delay)
            resp = answer_question(
                rag_index=rag_index,
                question=question,
                top_k=args.top_k,
                model=args.model,
                api_key=api_key,
                min_score=args.min_score,
            )
            retrieved = resp.retrieved
            ret_s = resp.retrieval_latency_s
            llm_s = resp.llm_latency_s
            total_s = resp.total_latency_s
            answer = resp.answer
            pred_nf = resp.is_not_found
            prompt_tok = resp.prompt_tokens
            comp_tok = resp.completion_tokens
            total_tok = resp.total_tokens

        source_hit, full_hit = (
            check_hit_at_k(retrieved, exp_src, exp_phr) if answerable == "yes" else (None, None)
        )
        correct_nf = (pred_nf is True) if (answerable == "no" and pred_nf is not None) else (
            False if (answerable == "no" and pred_nf is False) else None
        )

        top_sources = " | ".join(f"{r.rank}:{r.chunk.source_file} ({r.score:.3f})" for r in retrieved)
        top_passages = "\n\n---\n\n".join(
            f"[Passage {r.rank} | {r.chunk.source_file} | score={r.score:.3f}]\n{r.chunk.text}"
            for r in retrieved
        )

        detail_rows.append(
            {
                "config": label,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "question": question,
                "answerable": answerable,
                "expected_source_file": exp_src,
                "expected_phrase": exp_phr,
                "top_3_sources": top_sources,
                "source_hit_at_3": source_hit,
                "hit_at_3": full_hit,
                "model_answer": answer,
                "predicted_not_found": pred_nf,
                "correct_not_found": correct_nf,
                "retrieval_latency_s": round(ret_s, 4),
                "llm_latency_s": round(llm_s, 4),
                "total_latency_s": round(total_s, 4),
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "total_tokens": total_tok,
                "retrieved_passages": top_passages,
                "human_grade": "",
                "notes": "",
            }
        )

    ans_rows = [r for r in detail_rows if r["answerable"] == "yes"]
    unans_rows = [r for r in detail_rows if r["answerable"] == "no"]

    hit_rate = (
        round(sum(1 for r in ans_rows if r["hit_at_3"] is True) / len(ans_rows), 4)
        if ans_rows
        else None
    )
    src_hit_rate = (
        round(sum(1 for r in ans_rows if r["source_hit_at_3"] is True) / len(ans_rows), 4)
        if ans_rows
        else None
    )
    nf_rate = (
        round(sum(1 for r in unans_rows if r["correct_not_found"] is True) / len(unans_rows), 4)
        if (unans_rows and not args.retrieval_only)
        else None
    )

    n_q = len(detail_rows)
    summary = {
        "config": label,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "num_chunks": len(rag_index.chunks),
        "index_build_s": round(build_s, 3),
        "num_questions": n_q,
        "num_answerable": len(ans_rows),
        "num_unanswerable": len(unans_rows),
        "hit_at_3": hit_rate,
        "source_hit_at_3": src_hit_rate,
        "correct_not_found_rate": nf_rate,
        "avg_retrieval_latency_s": round(sum(r["retrieval_latency_s"] for r in detail_rows) / n_q, 4),
        "avg_llm_latency_s": round(sum(r["llm_latency_s"] for r in detail_rows) / n_q, 4)
        if not args.retrieval_only
        else None,
        "avg_total_latency_s": round(sum(r["total_latency_s"] for r in detail_rows) / n_q, 4),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in detail_rows) if not args.retrieval_only else None,
        "total_completion_tokens": sum(r["completion_tokens"] for r in detail_rows) if not args.retrieval_only else None,
        "total_tokens": sum(r["total_tokens"] for r in detail_rows) if not args.retrieval_only else None,
        "avg_tokens_per_question": round(sum(r["total_tokens"] for r in detail_rows) / n_q, 1)
        if not args.retrieval_only
        else None,
    }
    return summary, detail_rows


def main() -> int:
    args = parse_args()
    q_path = Path(args.questions)
    questions = load_questions(q_path)

    if not questions:
        print(
            f"`{q_path}` currently has headers only (0 questions).\n"
            "Add your test questions to questions.csv and run:\n"
            "    python evaluate.py\n"
            "Example row:\n"
            "    How many business days do Stripe refunds take?,stripe_refunds.txt,5-10 business days,yes\n"
            "    What is Apple Pay's refund fee in Antarctica?,,,no"
        )
        return 0

    api_key = None
    if not args.retrieval_only:
        api_key = get_api_key()

    print(f"Loaded {len(questions)} questions from {q_path}.")
    print(f"Loading embedding model: {args.embedding_model} ...")
    embedder = load_embedder(args.embedding_model)

    configs = [
        ("small", args.small_chunk, args.small_overlap),
        ("large", args.large_chunk, args.large_overlap),
    ]

    summaries: List[Dict] = []
    all_details: List[Dict] = []
    for idx, (label, csize, coverlap) in enumerate(configs):
        if idx > 0 and not args.retrieval_only and args.delay > 0:
            time.sleep(args.delay)
        summary, details = evaluate_chunk_config(
            label=label,
            chunk_size=csize,
            chunk_overlap=coverlap,
            questions=questions,
            docs_dir=args.docs,
            embedder=embedder,
            args=args,
            api_key=api_key,
        )
        summaries.append(summary)
        all_details.extend(details)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame(summaries)
    details_df = pd.DataFrame(all_details)

    summary_csv = out_dir / "eval_summary.csv"
    summary_json = out_dir / "eval_summary.json"
    details_csv = out_dir / "eval_answers_for_grading.csv"

    summary_df.to_csv(summary_csv, index=False, encoding="utf-8")
    details_df.to_csv(details_csv, index=False, encoding="utf-8")

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": "retrieval_only" if args.retrieval_only else "full_rag",
        "llm_model": None if args.retrieval_only else args.model,
        "embedding_model": args.embedding_model,
        "top_k": args.top_k,
        "min_score": args.min_score,
        "summary": summaries,
    }
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Evaluation Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved summary: {summary_csv}")
    print(f"Saved JSON:    {summary_json}")
    print(f"Saved answers: {details_csv} (open this to fill in human_grade and notes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
