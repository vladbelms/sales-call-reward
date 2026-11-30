# Sales Call Reward | Take-home Assignment

**Decision.** Use V3 for shadow scoring. Require approved product terms and independent sales preferences before fine-tuning. The local policy check uses the full observed prefix and verified terms. The proposed reward combines reply quality with a reply-specific signal fitted on observed next-turn reactions, without a direct reward for length.

On the 245 Q4 calls, post-call duration and wrap-up yield 1.000 AP when deliberately used in an audit control. The honest behavior model yields 0.257 signup AP. On 150 calls with an explicitly labeled next buyer reaction, context plus reply length gives 0.431 AP. V3 controls for length and yields 0.328 reaction AP against the 0.327 constant baseline, and 0.222 signup AP against 0.233. The notebook records the sensitivity checks and limits of the observed evidence.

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

Codex requests use your signed-in plan. Fresh Luna runs can vary. The notebook saves aggregate outputs for review on GitHub. To score a candidate, the notebook calls `check_policy` with the full observed prefix's contact limits and approved terms, `score_candidates(..., version="v2")` for rubric judgments, then `anchored_reward` for the V3 scalar, policy state and training mask.

## Tools used

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter, and ReportLab. GPT-6 Luna served as the judge via Codex. The next-turn reference uses the observed customer text and a fixed literal extractor. The prior [V2 experiment](https://github.com/vladbelms/sales-call-reward/tree/a9c47ac6a8be53a0cff692b973c99f3d6ed94fae) used Luna to draft alternatives. Codex assisted with implementation, analysis and writing.
