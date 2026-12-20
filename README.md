# RAG Answer Quality Lab

A small retrieval-augmented Q&A system over **28 documents** on machine-learning concepts, plus an
**evaluation harness** that measures retrieval hit-rate and answer faithfulness, and a write-up of
what failed and why.

> UrSpayce AI Labs - Step 3 project. Depth over breadth: the interesting part is the evaluation, not the chatbot.

## What is in this repo

| Path | Purpose |
|---|---|
| `data/docs/` | 28 plain-text documents (22 core topics + 6 deliberately confusable ones: batch vs layer norm, ridge vs lasso, precision/recall/F1 vs ROC-AUC) |
| `src/` | Pipeline: chunking, retrieval (TF-IDF or embeddings), generation, CLI |
| `eval/questions.json` | 30 questions: 15 direct, 5 multi-document, 5 unanswerable, 5 tricky |
| `eval/run_eval.py` | Eval harness: retrieval grid + answer metrics + failure report |
| `results/` | `results.csv`, `results.md`, per-question CSVs, `worst_cases.md` |
| `WRITEUP.md` | One-page analysis: what failed and why |
| `tests/`, `scripts/check_ready.py` | Smoke tests and a pre-submission check |

## Run steps

```bash
git clone <this-repo> && cd rag-answer-quality-lab
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Ask a question (works offline, no key needed)
python -m src.ask "What does the learning rate control in gradient descent?"

# 2. (Recommended) enable a free LLM for real generation + LLM-judged faithfulness
cp .env.example .env        # then edit: LLM_PROVIDER=groq (or gemini) and LLM_API_KEY=...

# 3. Run the full evaluation
python -m eval.run_eval --chunk-sizes 300,500,1000 --ks 2,4,6 --gen-all

# Optional: also compare sentence-transformer embeddings
pip install sentence-transformers
python -m eval.run_eval --backends tfidf,embed --gen-all
```

Without an API key the system runs in an **offline extractive mode** (it returns the best-matching sentence, or
refuses). That mode exists so the code is runnable anywhere and testable; the reported results should come from an LLM run.
Responses are cached in `.cache/`, so re-runs are fast and free.

## How it works

1. **Chunking:** fixed-size character windows (default 500 chars, 50 overlap), cut on word boundaries.
2. **Retrieval:** TF-IDF (unigrams+bigrams, cosine similarity) by default; optional `all-MiniLM-L6-v2` embeddings.
3. **Generation:** top-k chunks go into a prompt that says *answer only from the context, otherwise reply
   "I don't know based on the provided documents."*
4. **Evaluation** (`eval/`):
   - **Retrieval:** hit@1, hit@3, hit@k (any gold doc retrieved), doc recall@k (all gold docs, for multi-doc questions), MRR.
   - **Answer correctness:** gold keyword groups must appear in the answer (cheap, deterministic, imperfect).
   - **Refusal behaviour:** correct refusals on unanswerable questions; false refusals on answerable ones.
   - **Faithfulness:** (a) LLM-as-judge splits the answer into claims and checks each against the retrieved
     context; (b) a lexical word-overlap baseline as a sanity check on the judge.

## Results

<<FILL>> paste the table from `results/results.md` here after your real run (LLM mode).

## Limitations (read before trusting the numbers)

- Only 30 questions: one question is 3.3 points of any rate. Differences of a few points are noise.
- The corpus is small and clean, so retrieval is easier than in a real system.
- Keyword-based correctness can mark a right answer wrong (paraphrase) or a vague answer right.
- The LLM judge can be wrong, and can be lenient toward fluent answers; the lexical metric cannot detect
  a fluent but unsupported claim built from words that occur in the context.
- The question set and corpus were written for this lab, not drawn from real user traffic.

## AI tools used

<<FILL>> Edit this section so it matches what you actually did. Suggested starting point:

- **Claude (Anthropic)** generated the initial code scaffold (`src/`, `eval/`), the 28 corpus documents, and the
  first draft of the 30 evaluation questions.
- **Runtime LLM:** <<FILL: provider and model you used, e.g. Groq llama-3.3-70b-versatile>> for answer generation
  and for the faithfulness judge.
- **What I did myself:** <<FILL: e.g. reviewed and changed questions, ran every experiment, read the failing cases
  and wrote WRITEUP.md from the actual results>>.
