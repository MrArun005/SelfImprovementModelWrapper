# Baseline: untrained Qwen2.5-Coder-7B on the 400-problem exam

Same exam as the 1.5B loops (APPS stdio + fn, split seed 20261129, holdout 400), 10 attempts per problem at
temperature 0.2, pass@1 = mean fraction of passing attempts. Run on Kaggle CPU jobs sic-7bexam-0..9 (profile
rsi-7b-exam); compared problem by problem with the best 1.5B model (GRPO chain round 5, examined by the same CPU
pipeline: rsi-cpu/exam.jsonl, model round 0). Measurement only, no training, not pre-registered.

| Model | Exam pass@1 (400 problems) |
|---|---|
| Qwen2.5-Coder-7B, untrained | **46.0%** |
| Qwen2.5-Coder-1.5B, GRPO round 5 (best so far) | 32.3% |
| **Difference (7B - 1.5B)** | **+13.8 pts, paired bootstrap 95% CI [+10.3, +17.3]** |

- Problems the 7B solves at least once and the 1.5B never: 80; the reverse: 14.
- Problems where the 7B does better: 109; worse: 27.
