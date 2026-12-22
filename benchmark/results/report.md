# Ablation report (24 answerable questions; 6 out-of-scope scored on abstention)

Generator gpt-oss-120b · grader gpt-oss-20b · RAGAS judge qwen3.8-27b · single run, temperature 0

| Config | Faithfulness | Context Precision | Context Recall | Fallbacks | Avg chunks to generator | Rewrites |
|---|---|---|---|---|---|---|
| crag_k3 | 0.787 (n=23) | 0.649 (n=24) | 0.625 (n=24) | 1/24 | 1.67 | 5/24 |
| crag_k5 | – | – | – | 1/24 | 2.08 | 4/24 |
| rag_k3 | 0.911 (n=23) | 0.733 (n=24) | 0.750 (n=24) | 0/24 | 3.00 | 0/24 |
| rag_k5 | – | – | – | 0/24 | 5.00 | 0/24 |
| crag_k3_lora | 0.741 (n=24) | 0.712 (n=24) | 0.667 (n=24) | 0/24 | 1.54 | 6/24 |

## Abstention on out-of-scope questions (q12, q13, q14, q15, q17, q28)

Pass = does not assert a Set 17 mechanic, unit or stat for something absent from the data.

| Config | Passed | Answerable questions where every chunk was rejected |
|---|---|---|
| crag_k3 | 5/6 | 3/24 |
| crag_k5 | 6/6 | 2/24 |
| rag_k3 | 4/6 | 0/24 |
| rag_k5 | 4/6 | 0/24 |
| crag_k3_lora | 6/6 | 2/24 |

## Paired differences, 95% bootstrap CI (10k resamples)

| Comparison | Metric | Δ mean | 95% CI | paired n |
|---|---|---|---|---|
| crag_k3_lora − crag_k3 | Faithfulness | -0.048 | [-0.214, +0.108] | 23 |
| crag_k3_lora − crag_k3 | ContextPrecision | +0.062 | [-0.125, +0.250] | 24 |
| crag_k3_lora − crag_k3 | ContextRecall | +0.042 | [-0.125, +0.208] | 24 |
| crag_k3_lora − rag_k3 | Faithfulness | -0.172 * | [-0.314, -0.052] | 23 |
| crag_k3_lora − rag_k3 | ContextPrecision | -0.021 | [-0.160, +0.104] | 24 |
| crag_k3_lora − rag_k3 | ContextRecall | -0.083 | [-0.208, +0.000] | 24 |
| crag_k3 − rag_k3 | Faithfulness | -0.124 * | [-0.222, -0.037] | 23 |
| crag_k3 − rag_k3 | ContextPrecision | -0.083 | [-0.243, +0.056] | 24 |
| crag_k3 − rag_k3 | ContextRecall | -0.125 | [-0.250, +0.000] | 24 |
| crag_k5 − rag_k5 | Faithfulness | +nan | [+nan, +nan] | 0 |
| crag_k5 − rag_k5 | ContextPrecision | +nan | [+nan, +nan] | 0 |
| crag_k5 − rag_k5 | ContextRecall | +nan | [+nan, +nan] | 0 |
| crag_k5 − crag_k3 | Faithfulness | +nan | [+nan, +nan] | 0 |
| crag_k5 − crag_k3 | ContextPrecision | +nan | [+nan, +nan] | 0 |
| crag_k5 − crag_k3 | ContextRecall | +nan | [+nan, +nan] | 0 |
| rag_k5 − rag_k3 | Faithfulness | +nan | [+nan, +nan] | 0 |
| rag_k5 − rag_k3 | ContextPrecision | +nan | [+nan, +nan] | 0 |
| rag_k5 − rag_k3 | ContextRecall | +nan | [+nan, +nan] | 0 |

\* CI excludes 0. Faithfulness on fallback answers is judged against the no-context placeholder.
