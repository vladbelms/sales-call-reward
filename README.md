# Sales Call Reward | Take-home Assignment

GPT-6 Luna scores a proposed salesperson reply against a three-question rubric. The notebook checks how the score ranks alternative replies and how it relates to observed signups. Logistic regression measures whether reply signals add predictive information about signup.

The judge matched 12 of 12 final synthetic comparisons. On 245 historical holdout calls, reward AP was 0.195, versus 0.233 for constant ranking. Adding reply features improved the logistic baseline from 0.264 to 0.324 AP.

- [Reward design memo](reward-design.pdf)
- [Executed analysis notebook](analysis.ipynb)

## Reproduce the analysis

Use Python 3.12 and a Codex CLI session signed in with ChatGPT that has access to GPT-6 Luna. Put the supplied CSV at `data/candidate_sales_calls.csv` or set `SALES_CALLS_CSV` to its local path. Use this run mode where the evaluator may process masked excerpts. The notebook sends each historical case as up to six masked preceding turns and one masked reply. The score cache and original CSV stay outside version control.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
codex login status
mkdir -p .runs
python -m nbconvert --execute --to notebook --output-dir .runs analysis.ipynb
```

Codex requests use your signed-in plan. The checked-in synthetic cases are fictional and frozen for comparison. Regenerating their text is unnecessary for reproducing the check. The notebook saves aggregate outputs for review on GitHub.

## Tools used

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter, and ReportLab. GPT-6 Luna drafted the synthetic response pairs and served as the judge via Codex. Codex assisted with implementation, review, and writing.
