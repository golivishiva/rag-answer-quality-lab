"""Answer generation: LLM when configured, otherwise a transparent extractive fallback."""
import re
from .config import REFUSAL_PHRASE
from .llm import chat, llm_enabled

SYSTEM = (
    "You answer questions using ONLY the numbered context passages provided. "
    f"If the context does not contain the answer, reply exactly: {REFUSAL_PHRASE} "
    "Do not use outside knowledge. Be concise: 1-3 sentences."
)

STOP = set("""a an the of to in on for and or is are was were be been being what which who whom whose when where why how
does do did can could should would will with by from as at it its this that these those than then there their they
you your i we our us about into over under between both each other such used use using""".split())

OFFLINE_MIN_OVERLAP = 0.5  # fraction of question content-words a sentence must contain


def tokens(s: str):
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in STOP]


def sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def is_refusal(answer: str) -> bool:
    a = answer.lower()
    return any(m in a for m in ("don't know based", "do not know based", "i don't know", "cannot answer",
                                "not contain", "no information", "not mentioned", "not provided"))


def build_prompt(question: str, retrieved):
    ctx = "\n\n".join(f"[{i + 1}] (source: {r['doc_id']})\n{r['text']}" for i, r in enumerate(retrieved))
    return f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"


def _extractive(question, retrieved):
    q = set(tokens(question))
    best, best_score = None, 0.0
    for r in retrieved:
        for s in sentences(r["text"]):
            score = len(q & set(tokens(s))) / max(len(q), 1)
            if score > best_score:
                best, best_score = s, score
    if best is None or best_score < OFFLINE_MIN_OVERLAP:
        return REFUSAL_PHRASE
    return best


def answer(question: str, retrieved):
    """Return dict(answer, refused, mode)."""
    if llm_enabled():
        text = chat([{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": build_prompt(question, retrieved)}])
        mode = "llm"
    else:
        text, mode = _extractive(question, retrieved), "offline-extractive"
    return {"answer": text, "refused": is_refusal(text), "mode": mode}
