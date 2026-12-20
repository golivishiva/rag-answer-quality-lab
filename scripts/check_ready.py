"""Pre-submission check:  python scripts/check_ready.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
problems = []

for name in ("README.md", "WRITEUP.md", "results/worst_cases.md"):
    p = ROOT / name
    if not p.exists():
        problems.append(f"missing {name}")
    elif "<<FILL>>" in p.read_text(encoding="utf-8"):
        problems.append(f"{name} still contains <<FILL>> placeholders")

res = ROOT / "results" / "results.md"
if not res.exists():
    problems.append("results/results.md missing - run: python -m eval.run_eval --gen-all")
else:
    txt = res.read_text(encoding="utf-8")
    if "offline-extractive" in txt:
        problems.append("results were produced in offline mode - set LLM_PROVIDER/LLM_API_KEY and re-run")
    if "llm_faith" in txt and "| llm_faith |" in txt and txt.count("|  |") > 20:
        problems.append("many empty cells in results table - run with --gen-all")

n_docs = len(list((ROOT / "data" / "docs").glob("*.txt")))
if n_docs < 20:
    problems.append(f"only {n_docs} documents (need 20+)")

if problems:
    print("NOT READY:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("All checks passed. Push to a PUBLIC GitHub repo.")
