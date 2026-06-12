"""
Evaluation runner — Agni AI Agent
Team Dynamite Boosters | Mozilla.ai Hackathon

Usage:
    python eval/run_eval.py
    python eval/run_eval.py --questions eval/questions.yaml --verbose

Scores each answer on:
  - Routing correctness: did the agent use the right source(s)?
  - Keyword coverage:    do expected keywords appear in the answer?
"""

# Suppress HF warning
import os
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import sys
import json
from pathlib import Path

import yaml

# Import our custom agent
sys.path.insert(0, str(Path(__file__).parent.parent / "agent"))
from main import run_agent, load_vector_store, search_local_docs, CONFIDENCE_THRESHOLD, VECTOR_STORE_PATH


def load_questions(path: str) -> list[dict]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return data["questions"]


def score_answer(answer: str, question: dict, used_web: bool) -> dict:
    answer_lower = answer.lower()

    # Keyword scoring
    expected_keywords = question.get("expected_keywords", [])
    keywords_found   = [kw for kw in expected_keywords if kw.lower() in answer_lower]
    keywords_missing = [kw for kw in expected_keywords if kw.lower() not in answer_lower]
    keyword_score    = len(keywords_found) / len(expected_keywords) if expected_keywords else 1.0

    # Routing correctness
    used_local = any(
        term in answer_lower
        for term in ["agni ai", "local", "knowledge base", "vastu", "doc", "private"]
    )

    category = question.get("category", "unknown")
    if category == "local_only":
        routing_correct = (not used_web) or keyword_score >= 0.5
    elif category == "external_only":
        routing_correct = used_web or keyword_score >= 0.5
    elif category == "hybrid":
        routing_correct = (used_local and used_web) or keyword_score >= 0.5
    elif category == "negative":
        routing_correct = any(
            phrase in answer_lower
            for phrase in ["don't know", "not found", "no information", "don't have",
                           "not in", "outside", "cannot find"]
        )
    else:
        routing_correct = True

    return {
        "keyword_score":    keyword_score,
        "keywords_found":   keywords_found,
        "keywords_missing": keywords_missing,
        "routing_correct":  routing_correct,
        "used_web":         used_web,
        "category":         category,
    }


def run_eval(questions_path: str, verbose: bool = False) -> None:
    questions = load_questions(questions_path)
    print(f"Loaded {len(questions)} evaluation questions\n")

    # Pre-load vector store once
    try:
        store = load_vector_store(VECTOR_STORE_PATH)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return

    results = []
    for i, q in enumerate(questions):
        label = q["query"][:65] + ("..." if len(q["query"]) > 65 else "")
        print(f"[{i+1}/{len(questions)}] {label}")

        try:
            # Check routing decision before running full agent
            _, confidence = search_local_docs(q["query"], store)
            used_web = confidence < CONFIDENCE_THRESHOLD

            # Run agent (captures stdout internally; we capture return value)
            answer = run_agent(q["query"])

            scores = score_answer(answer, q, used_web)
            scores["query"]  = q["query"]
            scores["answer"] = answer[:200] + "..." if len(answer) > 200 else answer
            scores["error"]  = None
            scores["confidence"] = round(confidence, 3)

        except Exception as e:
            scores = {
                "query":            q["query"],
                "answer":           "",
                "keyword_score":    0.0,
                "keywords_found":   [],
                "keywords_missing": q.get("expected_keywords", []),
                "routing_correct":  False,
                "used_web":         False,
                "category":         q.get("category", "unknown"),
                "confidence":       0.0,
                "error":            str(e),
            }

        results.append(scores)

        if verbose:
            status = "✅" if scores["routing_correct"] else "❌"
            web_tag = "🌐 web used" if scores["used_web"] else "📁 local only"
            print(f"   {status} {web_tag} | conf={scores['confidence']:.2f} | "
                  f"keywords={scores['keyword_score']:.0%} | "
                  f"routing={'correct' if scores['routing_correct'] else 'WRONG'}")
            if scores.get("keywords_missing"):
                print(f"   missing keywords: {scores['keywords_missing']}")
            if scores["error"]:
                print(f"   ⚠️  Error: {scores['error']}")
        print()

    # ── Summary Report ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("EVALUATION REPORT — Agni AI Agent")
    print("Team Dynamite Boosters | Mozilla.ai Hackathon")
    print("=" * 70)

    categories = {}
    for r in results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"total": 0, "routing_correct": 0, "keyword_scores": []}
        categories[cat]["total"] += 1
        if r["routing_correct"]:
            categories[cat]["routing_correct"] += 1
        categories[cat]["keyword_scores"].append(r["keyword_score"])

    for cat, stats in categories.items():
        routing_pct = stats["routing_correct"] / stats["total"] * 100
        avg_kw      = sum(stats["keyword_scores"]) / len(stats["keyword_scores"]) * 100
        icon = {"local_only": "📁", "external_only": "🌐", "hybrid": "🔀", "negative": "🚫"}.get(cat, "•")
        print(f"\n  {icon} {cat.upper()} ({stats['total']} questions)")
        print(f"     Routing accuracy : {routing_pct:.0f}%")
        print(f"     Keyword coverage : {avg_kw:.0f}%")

    total          = len(results)
    total_routing  = sum(1 for r in results if r["routing_correct"])
    total_keyword  = sum(r["keyword_score"] for r in results) / total * 100
    errors         = sum(1 for r in results if r["error"])

    print(f"\n  OVERALL ({total} questions)")
    print(f"     Routing accuracy : {total_routing / total * 100:.0f}%")
    print(f"     Keyword coverage : {total_keyword:.0f}%")
    if errors:
        print(f"     Errors           : {errors}")
    print("=" * 70)

    # Save JSON report
    report_path = Path("eval/report.json")
    report_path.parent.mkdir(exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed report saved to {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Agni AI evaluation")
    parser.add_argument("--questions", default="eval/questions.yaml")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    run_eval(args.questions, args.verbose)


if __name__ == "__main__":
    main()
