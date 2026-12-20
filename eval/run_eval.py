"""Evaluation harness.

Retrieval grid (backend x chunk size x k) is always computed - it needs no LLM.
Generation metrics (correctness, refusals, faithfulness) are computed for the baseline
config, or for every config with --gen-all.

    python -m eval.run_eval
    python -m eval.run_eval --chunk-sizes 300,500,1000 --ks 2,4,6 --gen-all
"""
import argparse
import itertools
import json
import statistics as st

import pandas as pd

from src.chunking import build_chunks, load_docs
from src.config import DEFAULT_CHUNK_SIZE, DEFAULT_K, DEFAULT_OVERLAP, QUESTIONS_PATH, RESULTS_DIR
from src.generator import answer as generate
from src.llm import llm_enabled
from src.retriever import Retriever
from eval.metrics import (doc_ranking, keyword_correct, lexical_faithfulness,
                          llm_faithfulness, retrieval_scores)


def mean(xs):
    xs = [x for x in xs if x is not None and not pd.isna(x)]
    return round(st.mean(xs), 3) if xs else None


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def run_generation(questions, retr, k):
    rows = []
    for q in questions:
        hits = retr.search(q["question"], k)
        out = generate(q["question"], hits)
        answerable = bool(q["gold_docs"])
        row = {"id": q["id"], "type": q["type"], "question": q["question"],
               "gold_docs": ",".join(q["gold_docs"]), "retrieved": ",".join(doc_ranking(hits)),
               "answer": out["answer"], "refused": out["refused"], "mode": out["mode"]}
        if answerable:
            row.update(retrieval_scores(hits, q["gold_docs"], k))
            row["correct"] = (not out["refused"]) and keyword_correct(out["answer"], q["keywords_all"])
        else:
            row["correct_refusal"] = out["refused"]
        if not out["refused"]:
            row["lex_faith"] = round(lexical_faithfulness(out["answer"], hits), 3)
            row["llm_faith"] = llm_faithfulness(out["answer"], hits)
        row["top_score"] = round(hits[0]["score"], 3)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_generation(df):
    ans = df[df["gold_docs"] != ""]
    unans = df[df["gold_docs"] == ""]
    return {
        "answer_acc": mean(ans["correct"].astype(float)),
        "false_refusal": mean(ans["refused"].astype(float)),
        "refusal_acc(unans)": mean(unans["correct_refusal"].astype(float)),
        "lex_faith": mean(df.get("lex_faith", pd.Series(dtype=float)).tolist()),
        "llm_faith": mean(df.get("llm_faith", pd.Series(dtype=float)).tolist()),
    }


def write_worst_cases(df, label, path):
    lines = [f"# Failure cases - {label}\n",
             "Use these to write WRITEUP.md. For each one, open the retrieved chunks and decide the REAL cause.\n"]
    n = 0
    for _, r in df.iterrows():
        answerable = r["gold_docs"] != ""
        reason = None
        if answerable and r.get("hit@k", 1) == 0:
            reason = "RETRIEVAL MISS - gold document not in top-k"
        elif answerable and r["refused"]:
            reason = "FALSE REFUSAL - answerable but model said I don't know"
        elif answerable and not r["correct"]:
            reason = "WRONG/INCOMPLETE ANSWER - gold doc retrieved but keywords missing"
        elif not answerable and not r["refused"]:
            reason = "HALLUCINATION - unanswerable question was answered"
        elif isinstance(r.get("llm_faith"), float) and r["llm_faith"] < 0.8:
            reason = "LOW FAITHFULNESS - claims not supported by context"
        if reason:
            n += 1
            lines += [f"## {n}. {r['id']} ({r['type']}) - {reason}",
                      f"- **Question:** {r['question']}",
                      f"- **Gold docs:** {r['gold_docs'] or '(none - unanswerable)'}",
                      f"- **Retrieved (ranked):** {r['retrieved']}",
                      f"- **Answer:** {r['answer']}",
                      f"- **Your diagnosis:** <<FILL>>\n"]
    if n == 0:
        lines.append("No failures detected for this configuration.")
    path.write_text("\n".join(lines), encoding="utf-8")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="tfidf")
    ap.add_argument("--chunk-sizes", default="300,500,1000")
    ap.add_argument("--ks", default="2,4,6")
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    ap.add_argument("--gen-all", action="store_true", help="run generation for every config (more LLM calls)")
    ap.add_argument("--limit", type=int, default=None, help="only first N questions (debug)")
    a = ap.parse_args()

    backends = a.backends.split(",")
    sizes = [int(x) for x in a.chunk_sizes.split(",")]
    ks = [int(x) for x in a.ks.split(",")]
    questions = json.loads(QUESTIONS_PATH.read_text())[: a.limit]
    docs = load_docs()
    RESULTS_DIR.mkdir(exist_ok=True)
    mode = "LLM (" + __import__("src.config", fromlist=["provider"]).provider() + ")" if llm_enabled() else "offline-extractive"
    print(f"{len(docs)} documents, {len(questions)} questions, generator mode: {mode}")

    rows, base_label, base_df = [], None, None
    for backend, size in itertools.product(backends, sizes):
        chunks = build_chunks(docs, size, a.overlap)
        retr = Retriever(chunks, backend)
        for k in ks:
            ans_q = [q for q in questions if q["gold_docs"]]
            sc = [retrieval_scores(retr.search(q["question"], k), q["gold_docs"], k) for q in ans_q]
            row = {"backend": backend, "chunk_size": size, "k": k, "n_chunks": len(chunks),
                   "hit@1": mean([s["hit@1"] for s in sc]), "hit@3": mean([s["hit@3"] for s in sc]),
                   "hit@k": mean([s["hit@k"] for s in sc]), "recall@k": mean([s["recall@k"] for s in sc]),
                   "MRR": mean([s["rr"] for s in sc])}
            is_base = (size == DEFAULT_CHUNK_SIZE and k == DEFAULT_K and backend == backends[0])
            if a.gen_all or is_base:
                gdf = run_generation(questions, retr, k)
                row.update(summarize_generation(gdf))
                label = f"{backend}, chunk={size}, k={k}"
                gdf.to_csv(RESULTS_DIR / f"per_question_{backend}_c{size}_k{k}.csv", index=False)
                if is_base:
                    base_label, base_df = label, gdf
            rows.append(row)
            print("done:", backend, size, k)

    grid = pd.DataFrame(rows)
    grid.to_csv(RESULTS_DIR / "results.csv", index=False)

    md = ["# Results\n", f"Generator mode: **{mode}**. Questions: {len(questions)} "
          f"({sum(1 for q in questions if q['gold_docs'])} answerable). "
          f"Baseline: chunk={DEFAULT_CHUNK_SIZE}, k={DEFAULT_K}.\n",
          "## Retrieval + answer quality grid\n", md_table(grid), ""]
    if base_df is not None:
        by_type = []
        for t, g in base_df.groupby("type"):
            r = {"type": t, "n": len(g)}
            if t == "unanswerable":
                r["correct_refusal"] = mean(g["correct_refusal"].astype(float))
            else:
                r["hit@k"] = mean(g["hit@k"]); r["answer_acc"] = mean(g["correct"].astype(float))
            by_type.append(r)
        md += [f"## Breakdown by question type ({base_label})\n", md_table(pd.DataFrame(by_type)), ""]
        n = write_worst_cases(base_df, base_label, RESULTS_DIR / "worst_cases.md")
        md.append(f"{n} failure cases listed in `results/worst_cases.md`.")
    (RESULTS_DIR / "results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    main()
