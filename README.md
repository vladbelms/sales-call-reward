# Sales Call Reward

1. [Analysis notebook](analysis.ipynb) — data checks, conversation features, and a signup baseline.
2. [Reward design memo](reward-design.pdf) — reward formula, validation, safeguards, and a two-week plan.

## Reproduce the notebook

Use Python 3.12 and place the supplied file at `data/candidate_sales_calls.csv`, or set `SALES_CALLS_CSV` to its path. The outcome check uses a Codex CLI session signed in with ChatGPT and access to GPT-6 Luna. Its inputs are masked excerpts. The notebook includes the executed results for review.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r support/requirements.txt
mkdir -p .runs
python -m nbconvert --execute --to notebook --output-dir .runs analysis.ipynb
```
