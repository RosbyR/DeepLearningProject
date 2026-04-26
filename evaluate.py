"""
evaluate.py — Test the RAG pipeline against known questions from your course notes.

Usage:
    python evaluate.py

Requires the vectorstore to be built first (upload PDFs in the Streamlit app or run ingest.py).
Results are printed to the terminal and saved to eval_results.json.
"""

import json
import time
from rag import answer

# ── Questions drawn directly from course lecture slides ───────────────────────
EVAL_QUESTIONS = [
    {
        "id": 1,
        "source": "02.AI-Fundamentals",
        "question": "What are the six phases of the CRISP-DM methodology?",
        "expected_keywords": ["business understanding", "data understanding", "data preparation",
                              "modeling", "evaluation", "deployment"],
    },
    {
        "id": 2,
        "source": "02.AI-Fundamentals",
        "question": "What is the difference between supervised and unsupervised machine learning?",
        "expected_keywords": ["labeled", "label", "predict", "pattern", "undetected"],
    },
    {
        "id": 3,
        "source": "02.AI-Fundamentals",
        "question": "What is Agentic AI and when did it emerge?",
        "expected_keywords": ["goals", "decisions", "actions", "2025"],
    },
    {
        "id": 4,
        "source": "SP26-5350-chatGPT",
        "question": "What are the six use cases for embeddings listed in the course notes?",
        "expected_keywords": ["search", "clustering", "recommendations", "anomaly", "diversity", "classification"],
    },
    {
        "id": 5,
        "source": "SP26-5350-chatGPT",
        "question": "What is the difference between extractive and abstractive summarization?",
        "expected_keywords": ["extractive", "abstractive", "original text", "new text", "paraphras"],
    },
    {
        "id": 6,
        "source": "SP26-5350-chatGPT",
        "question": "What is chain-of-thought prompting and how does it improve model reasoning?",
        "expected_keywords": ["step", "reasoning", "explain", "calculation"],
    },
    {
        "id": 7,
        "source": "SP26-5350-chatGPT",
        "question": "What are the three OpenAI models mentioned in the course (GPT-3, Codex, DALL-E) and what does each do?",
        "expected_keywords": ["gpt-3", "text", "codex", "code", "dall", "image"],
    },
    {
        "id": 8,
        "source": "Vibe-coding",
        "question": "What percentage of developers are using AI in their toolset according to the vibe coding lecture?",
        "expected_keywords": ["90%", "90"],
    },
    {
        "id": 9,
        "source": "Vibe-coding",
        "question": "What are the key concerns about AI-assisted coding in education listed in the course?",
        "expected_keywords": ["blind trust", "shortcut", "skills gap", "human-in-the-loop"],
    },
    {
        "id": 10,
        "source": "01.ClassIntro",
        "question": "What are the six class tooling categories used in this course?",
        "expected_keywords": ["cloud", "jupyter", "ssh", "collaboration", "genai", "gpu"],
    },
]


def score_answer(answer_text: str, keywords: list[str]) -> tuple[int, list[str]]:
    """Count how many expected keywords appear in the answer (case-insensitive)."""
    answer_lower = answer_text.lower()
    found = [kw for kw in keywords if kw.lower() in answer_lower]
    return len(found), found


def run_evaluation() -> None:
    print("=" * 60)
    print("RAG Study Buddy — Evaluation")
    print("=" * 60)

    results = []
    total_keyword_score = 0
    total_possible = 0

    for q in EVAL_QUESTIONS:
        print(f"\nQ{q['id']} [{q['source']}]: {q['question']}")
        print("-" * 50)

        t0 = time.time()
        result = answer(q["question"], k=5)
        elapsed = time.time() - t0

        ans = result["answer"]
        print(f"Answer: {ans[:300]}{'...' if len(ans) > 300 else ''}")

        hits, found = score_answer(ans, q["expected_keywords"])
        total = len(q["expected_keywords"])
        total_keyword_score += hits
        total_possible += total

        top_source = result["sources"][0] if result["sources"] else {}
        print(f"\nKeyword hits: {hits}/{total} — found: {found}")
        print(f"Top source: {top_source.get('source', 'N/A')} p.{top_source.get('page', '?')}")
        print(f"Response time: {elapsed:.1f}s")

        results.append({
            "id":               q["id"],
            "source":           q["source"],
            "question":         q["question"],
            "answer":           ans,
            "keyword_hits":     hits,
            "keyword_total":    total,
            "keyword_score_pct": round(100 * hits / total, 1),
            "response_time_s":  round(elapsed, 2),
            "top_source":       top_source.get("source", "N/A"),
        })

    # ── Summary ───────────────────────────────────────────────────────────────
    avg_time = sum(r["response_time_s"] for r in results) / len(results)
    keyword_pct = round(100 * total_keyword_score / total_possible, 1)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Questions evaluated : {len(results)}")
    print(f"Overall keyword coverage: {total_keyword_score}/{total_possible} ({keyword_pct}%)")
    print(f"Average response time   : {avg_time:.1f}s")
    print()

    for r in results:
        bar = "#" * r["keyword_hits"] + "." * (r["keyword_total"] - r["keyword_hits"])
        print(f"  Q{r['id']:2d} [{bar}] {r['keyword_score_pct']:5.1f}%  ({r['response_time_s']:.1f}s)  {r['question'][:55]}")

    # Save results
    output = {
        "summary": {
            "total_questions":        len(results),
            "overall_keyword_pct":    keyword_pct,
            "avg_response_time_s":    round(avg_time, 2),
        },
        "results": results,
    }
    with open("eval_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nFull results saved to eval_results.json")


if __name__ == "__main__":
    run_evaluation()
