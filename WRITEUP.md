# What failed and why

*Fill every `<<FILL>>` using YOUR numbers from `results/results.md` and the cases in `results/worst_cases.md`.
Keep it to one page. Specific beats impressive: name the question id, the chunk, and the real cause.*

## Setup in one paragraph
28 documents, 30 questions (25 answerable, 5 unanswerable). Baseline: <<FILL: backend, chunk size, k, LLM used>>.

## Headline numbers
<<FILL: 3-4 sentences. hit@1 / hit@k / MRR, answer accuracy, refusal accuracy on unanswerable questions, mean LLM faithfulness. Say which config was best and by how much, and whether that gap is bigger than the noise from only 30 questions.>>

## Failure 1: <<FILL: short title, e.g. "Unanswerable question that sounds answerable">>
- **Example:** <<FILL: question id + question + what the system answered>>
- **Why it failed:** <<FILL: the verified cause - look at the retrieved chunks; was it retrieval, the prompt, the model ignoring context, or the metric?>>
- **What I would change:** <<FILL>>

## Failure 2: <<FILL>>
- **Example:** <<FILL>>
- **Why it failed:** <<FILL>>
- **What I would change:** <<FILL>>

## Failure 3: <<FILL>>
- **Example:** <<FILL>>
- **Why it failed:** <<FILL>>
- **What I would change:** <<FILL>>

## Where the evaluation itself is unreliable
<<FILL: at least two points from your own checking, e.g. a case where the keyword check marked a correct answer wrong, or the LLM judge disagreed with your reading of the context. Compare llm_faith with lex_faith in the per-question CSV and say where they diverge.>>

## What the chunk-size / k experiments showed
<<FILL: what changed when chunk size went 300 -> 1000 and k went 2 -> 6; why you think so (e.g. longer chunks give more context but dilute the TF-IDF score; larger k helps multi-document questions but adds distractors).>>

## Next steps
<<FILL: 2-3 concrete fixes you would try first, in priority order.>>
