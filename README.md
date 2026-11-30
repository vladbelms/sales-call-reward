# Sales Call Reward | Take-home Assignment

**Decision.** Use V2 for shadow scoring. Require independent sales preferences and approved product terms before fine-tuning. The reward grades whether the reply addresses the buyer's issue and takes the smallest useful next step. It distinguishes missing verification from a claim that contradicts approved terms.

V2 matched the specified preference in 20 of 20 drafted pairs on masked historical buyer contexts, up from 2 of 20 for V1. On the common 245 historical calls, V2, V1 and the tested hybrid had signup AP of 0.200, 0.195 and 0.184, respectively. Constant ranking was 0.233. The notebook shows the context-matched signup comparison and limitations of each check.

- [Reward design memo](reward-design.pdf)
- [Executed analysis notebook](analysis.ipynb)

## Reproduce the analysis

Use Python 3.12 and a Codex CLI session signed in with ChatGPT that has access to GPT-6 Luna. Put the supplied CSV at `data/candidate_sales_calls.csv` or set `SALES_CALLS_CSV` to its local path. Use this run mode where the evaluator may process masked excerpts. The notebook sends up to six masked preceding turns and a reply per historical case. The score cache, masked call excerpts, drafted pairs tied to observed calls, and source CSV stay outside version control.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
codex login status
mkdir -p .runs
python -m nbconvert --execute --to notebook --output-dir .runs analysis.ipynb
```

Codex requests use your signed-in plan. Fresh Luna runs can vary. The checked-in policy cases are fictional and fixed. The notebook saves aggregate outputs for review on GitHub. Call `score_candidates(..., version="v2")` from `reward.py` for V2 scores, policy states, and eligibility decisions.

## Tools used

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter, and ReportLab. GPT-6 Luna drafted reply alternatives and served as the judge for both versions via Codex. Codex assisted with implementation, analysis, and writing.
