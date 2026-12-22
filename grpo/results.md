# Item-pick results: SFT vs GRPO (Qwen3-0.6B, LoRA, GTX 1060 6GB)

Run 2026-12-21 with `grpo/train.py` (batch 2, grad accum 4, fp32, thinking off, seed 0) and `grpo/eval.py` (greedy).
Held-out set: 415 prompts from 9 comps (221 hard). 95% CIs bootstrap over comps.

| Model | Steps | Train time | Accuracy | Hard accuracy | Invalid |
|---|---|---|---|---|---|
| Random | - | - | 0.333 | 0.333 | 0% |
| Global item ranking | - | - | 0.467 [0.389, 0.597] | 0.000 | 0% |
| Base Qwen3-0.6B | - | - | 0.031 [0.014, 0.046] | 0.027 | 91.1% |
| GRPO from base | 300 | 92 min | 0.361 [0.309, 0.418] | 0.421 [0.359, 0.489] | 0% |
| SFT | 300 | 35 min | 0.687 [0.603, 0.811] | 0.525 [0.417, 0.645] | 0% |
| SFT then GRPO | 300 + 300 | 35 + 44 min | 0.711 [0.633, 0.805] | 0.575 [0.438, 0.674] | 0% |

Paired differences (accuracy):
- GRPO from base minus SFT: -0.325 [-0.449, -0.234]
- SFT then GRPO minus SFT: +0.024 [-0.029, +0.062], not significant
- SFT then GRPO minus global ranking: +0.243 [+0.167, +0.297]

What it means:
- GRPO from base mostly learned the answer format (invalid answers 91% to 0%). Its picks stayed close to chance and below the global-ranking baseline. In 300 steps it saw about 0.27 epochs, against about 1.08 for SFT.
- GRPO after SFT added nothing measurable. In 93% of the groups all 4 samples got the same reward, because SFT had already fit the training prompts. A fair test would run SFT and GRPO on separate halves of the training data.
- One seed per method, and only 9 test comps, so the CIs are wide.
