#!/usr/bin/env bash
# One-shot: install, test, evaluate every config. Usage: bash run_all.sh
set -e
pip install -r requirements.txt
python -m unittest discover -s tests
python -m eval.run_eval --chunk-sizes 300,500,1000 --ks 2,4,6 --gen-all
echo "Now open results/results.md and results/worst_cases.md, then write WRITEUP.md"
