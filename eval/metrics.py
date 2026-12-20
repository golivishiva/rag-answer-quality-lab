"""Retrieval and answer-quality metrics."""
import json
import re
from src.generator import tokens
from src.llm import chat, llm_enabled


def doc_ranking(retrieved):
    seen, order = set(), []
    for r in retrieved:
        if r["doc_id"] not in seen:
            seen.add(r["doc_id"])
            order.append(r["doc_id"])
    return order


def retrieval_scores(retrieved, gold_docs, k):
    """hit@1, hit@3, hit@k (any gold doc), doc recall@k (all gold docs), reciprocal rank."""
    ranking, gold = doc_ranking(retrieved), set(gold_docs)
    first = next((i + 1 for i, d in enumerate(ranking) if d in gold), None)
    return {
        "hit@1": int(any(d in gold for d in ranking[:1])),
        "hit@3": int(any(d in gold for d in ranking[:3])),
        "hit@k": int(first is not None),
        "recall@k": len(gold & set(ranking)) / len(gold),
        "rr": 1.0 / first if first else 0.0,
    }


def keyword_correct(answer, keywords_all):
    """Every keyword group must appear; 'a|b' means either alternative is accepted."""
    a = answer.lower()
    return all(any(alt.strip() in a for alt in grp.lower().split("|")) for grp in keywords_all)


def lexical_faithfulness(answer, retrieved):
    """Cheap baseline: share of the answer's content words that occur in the retrieved context."""
    ctx = set(tokens(" ".join(r["text"] for r in retrieved)))
    ans = tokens(answer)
    return sum(t in ctx for t in ans) / len(ans) if ans else 1.0


JUDGE_SYSTEM = (
    "You are a strict fact-checker. Split the ANSWER into atomic factual claims. For each claim decide whether it is "
    "directly supported by the CONTEXT (not by your own knowledge). Reply with JSON only, in the form "
    '{"claims":[{"claim":"...","supported":true}]}'
)


def llm_faithfulness(answer, retrieved):
    """Fraction of answer claims supported by the context, judged by an LLM. None if unavailable/unparseable."""
    if not llm_enabled():
        return None
    ctx = "\n\n".join(r["text"] for r in retrieved)
    raw = chat([{"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nANSWER:\n{answer}"}], max_tokens=600)
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        claims = json.loads(m.group(0)).get("claims", [])
    except json.JSONDecodeError:
        return None
    if not claims:
        return None
    return sum(bool(c.get("supported")) for c in claims) / len(claims)
