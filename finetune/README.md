# Fine-tuned relevance grader (experiment)

Goal: replace CRAG's per-chunk relevance call (gpt-oss-20b) with a LoRA-tuned small Qwen classifier.
Offline experiment only. Render's free tier can't host PyTorch plus a model, so the live bot stays on Groq.

## Why the grader

Ablation on the 24 answerable golden questions (`benchmark/results/report.md`):
CRAG k=3 vs plain RAG k=3 faithfulness −0.124, 95% CI [−0.222, −0.037].
Almost all of the gap comes from 3 questions where the grader rejected every chunk.
In 2 of them (q22 Meepsie, q23 Cho'Gath) the exact right chunk was retrieved at rank 1, so those are grader false negatives.
In q27 the right chunk was at rank 4, which is a retrieval miss, not a grader error.

## Test set: `data/golden_pairs.jsonl`

Top-5 Pinecone chunks for each of the 24 answerable golden questions (120 pairs), labelled by hand
(drafted by Claude, to be reviewed by Vincent). Never used for training or for tuning the threshold.

**Rule:** label 1 if the chunk contains information that helps answer the question; partially relevant counts.

Borderline calls, made consistently:
- Radiant versions of an item (e.g. Radiant Guinsoo's for a Guinsoo question) = 1. They state the same effect.
- Augments that only *give* the item or champion asked about (Speedy Double Kill, Deadlier Caps, The Big Bang) = 0.
  They don't describe it.
- q10 Vanguard Emblem for "What is the Vanguard trait?" = 0. It names the trait but doesn't describe it.
- q11 the Sniper trait definition for "What champions have the Sniper trait?" = 0. It lists no champions.
  Samira and Ezreal = 1.
- q20/q21 any Gold / Prismatic augment chunk = 1, since each shows the tier label the reference answer is built from.
- q24 file-header chunks: the one containing "## Component Items … B.F. Sword" = 1, and Negatron Cloak = 1.
- q29 the High/Low Tempo glossary chunk = 1. It explains saving econ for interest.
- q19 has no relevant chunk in the top 5 (none of them is S tier), so that question is a retrieval miss.

Totals: 48/120 relevant; rank-0 chunk relevant for 19/24 questions.

## Results (top-3 pairs of the golden test set, 72 pairs / 24 questions)

| Grader | Precision | Recall | F1 | Questions with every chunk rejected |
|---|---|---|---|---|
| Keep all (plain RAG) | 0.514 | 1.000 | 0.679 | 0 |
| gpt-oss-20b (production) | 0.829 | 0.919 | 0.872 | 1 |
| Qwen3-0.6B LoRA v1 (239 mostly-direct questions) | 0.955 | 0.568 | 0.712 | 8 |
| Qwen3-0.6B LoRA v2 (+96 broad/category questions) | 0.917 | 0.892 | 0.904 | 2 |
| v2 + keep-top-1 fallback | 0.875 | 0.946 | 0.909 | 0 |

v2 − 20b F1: +0.032, 95% CI [−0.102, +0.163] (paired bootstrap over the 24 questions). Statistically a tie, not a win.

Caveats:
- The v2 data change was chosen after inspecting v1's errors on this test set (v1 over-rejected chunks that are one
  example of a broader category). The added questions are a general type drawn from non-golden chunks, with no golden
  questions or evidence chunks, but this is still one iteration informed by the test set.
- One seed, single run. Val-tuned thresholds: v1 0.95 (the edge of the search grid), v2 0.70.
- The 20b grader is nondeterministic across runs (q22 rejected in the ablation, kept here); the LoRA grader is deterministic.

## End-to-end: CRAG with the LoRA grader swapped in (`benchmark/ablate.py`, config `crag_k3_lora`)

Only the per-chunk relevance call changed (rewrite, hallucination check, generator and RAGAS judge unchanged).
24 answerable golden questions; paired bootstrap 95% CIs.

| Config | Faithfulness | Context Precision | Context Recall | Out-of-scope abstention |
|---|---|---|---|---|
| Plain RAG k=3 | 0.911 | 0.733 | 0.750 | 4/6 |
| CRAG k=3, 20b grader | 0.787 | 0.649 | 0.625 | 5/6 |
| CRAG k=3, LoRA grader | 0.741 | 0.712 | 0.667 | 6/6 |

LoRA − 20b grader: faithfulness −0.048 [−0.214, +0.108], precision +0.062 [−0.125, +0.250],
recall +0.042 [−0.125, +0.208]. No significant difference on any metric: the 0.6B grader matches the 20B end-to-end.
Both CRAG variants still trail plain RAG on faithfulness (LoRA −0.172 [−0.314, −0.052]). The 6/6 abstention is on the 6-question
golden subset only; on the 30-question out-of-scope set (`benchmark/abstention_eval.py`), CRAG (20b grader) and plain RAG refuse
equally often (27/30 vs 26/30), so CRAG has no measured benefit on this data.

## Quantization: ONNX Runtime dynamic int8 (negative result)

Question: can the v2 grader be made small enough to self-host on CPU without losing quality?
`finetune/quantize.py` merges the LoRA adapter (`merge_and_unload`), exports the classifier to ONNX fp32, and
quantizes it with `onnxruntime.quantization.quantize_dynamic` (weights int8, per-tensor, default settings).
Every projection MatMul and the score head became `MatMulInteger`, and the embedding became uint8.
The attention MatMuls stay fp32 because they multiply activations.

Export checks:
- Merged vs PEFT logits differ by at most 9.1e-06 (20 val pairs).
- ONNX fp32 vs merged PyTorch on all 220 val pairs: max |logit diff| 3.6e-05 at batch 1 and at padded batch 3,
  with 220/220 identical predictions at 0.70.
- The `tokenizers` ids are identical to `AutoTokenizer` on all val and golden pairs.

Thresholds were re-tuned on the val split only (train.py's grid and tie-break). Golden is top-3 pairs: 72 pairs, 24 questions.
CPU: AMD Ryzen 5 2600 (6 cores, AVX2, no VNNI), 6 intra-op threads. GPU: GTX 1060 6GB.
Latency includes tokenization: 240 timed calls after 10 warmup, over the golden top-3 pairs.
Batch 3 is one question's top-3 chunks, as CRAG grades them.

| Variant | val thr | Precision | Recall | F1 | Starved q | F1 / starved +fallback | F1 at 0.70 | Size on disk (MiB) | Batch 1 p50 / p95 (ms per pair) | Batch 3 p50 / p95 (ms per pair = per call ÷ 3) | Peak memory (MiB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PyTorch fp32, GPU | 0.70 | 0.917 | 0.892 | 0.904 | 2 | 0.909 / 0 | 0.904 | 1175* | 93 / 132 | 46 / 104 | 3218 (+2652 GPU) |
| PyTorch fp32, CPU | 0.70 | 0.917 | 0.892 | 0.904 | 2 | 0.909 / 0 | 0.904 | 1175* | 673 / 1784 | 634 / 2447 | 3579 |
| ONNX fp32, CPU | 0.70 | 0.917 | 0.892 | 0.904 | 2 | 0.909 / 0 | 0.904 | 2279 | 308 / 1122 | 426 / 1424 | 2165 |
| **ONNX int8, CPU** | 0.80 | 0.833 | 0.811 | **0.822** | **3** | 0.857 / 0 | 0.811 | **574** | 295 / 1087 | 368 / 1190 | **889** |

\* Base checkpoint as stored (bf16, 1137 MiB, upcast to fp32 at load) plus the 39 MiB adapter.
1 thread (a rough stand-in for a fractional cloud vCPU), ms per pair, p50 / p95:
- int8: 899 / 3789 at batch 1, 1308 / 4503 at batch 3.
- ONNX fp32: 1264 / 4687 at batch 1, 1619 / 5451 at batch 3.
- int8 peak memory is unchanged at 1 thread (888 MiB).

int8 at the original 0.70 threshold: P 0.811, R 0.811, F1 0.811, 3 starved. With fallback: F1 0.846, 0 starved.

Significance and agreement (paired bootstrap over the 24 questions, 10k resamples, seed 0):
- int8 − fp32 F1: −0.082, 95% CI [−0.150, −0.027]. The CI excludes 0, so int8 is significantly worse.
  All three fp32 variants give identical predictions, so this holds against each of them.
- int8 − gpt-oss-20b F1: −0.050, CI [−0.188, +0.078]. Not significantly different from the production grader.
- int8 and fp32 agree on 91.7% of the 72 pairs (90.3% when both use 0.70). Mean |prob diff| is 0.088, and the max is 0.97.
- Determinism: a second int8 session gave bit-identical probabilities on all val and golden pairs.
- PyTorch GPU at batch 1 matches the stored batch-16 predictions on 120/120 pairs (max |prob diff| 5e-05).

**Verdict: int8 misses the bar.** The bar has two parts:
- F1 within the fp32 bootstrap CI: passes. int8's 0.822 is inside fp32's F1 CI [0.795, 0.977].
- No more than 2 starved questions: fails. int8 starves 3.

Separately, the paired int8 − fp32 CI above excludes 0, so the F1 drop is significant too. The val split didn't show the drop (val F1 0.807 → 0.800),
but golden did. So `onnx_grader.py` was not added. What int8 did buy:
- 75% smaller on disk than ONNX fp32.
- 59% lower peak memory than ONNX fp32 (889 vs 2165 MiB).
- Almost no speedup at 6 threads (295 vs 308 ms p50). This CPU has no VNNI int8 instructions.
  The speedup over PyTorch CPU (673 → 295 ms) comes mostly from ONNX Runtime itself, not from int8.

**Render free tier (512 MB RAM): no.** The int8 process peaks at 889 MiB, and holds 554 MiB right after loading
before any inference, so it doesn't fit even before the bot's own memory is counted.

Caveats:
- One seed, one training run, and a small test set (72 pairs, 24 questions), so CIs are wide.
- Peak memory is the Windows peak working set (psutil `peak_wset`), not Linux RSS.
- Desktop latency doesn't transfer to a shared cloud vCPU.
- p95 is about 3-4× p50 for every CPU variant (1.4× on GPU). This follows input length: the benchmark pairs are
  50 tokens at p50 and 193 at p95. An earlier int8 run gave 275 ms p50 against 295 ms here, so the spread isn't run-to-run noise.
- Only default dynamic quantization (per-tensor) was tried. Per-channel weights or static int8 calibrated on
  train/val pairs might close the gap, but any such change is chosen after seeing this golden result.

Reproduce (from `chatbot/`, using `finetune/venv/Scripts/python`; this needs `onnx` and `onnxscript` in the venv).
Set `PYTHONIOENCODING=utf-8` on Windows, since the exporter prints emoji.
```
python finetune/quantize.py export      # merge + export + parity     -> finetune/onnx/fp32, results/quantize_parity.json
python finetune/quantize.py quantize    # dynamic int8                -> finetune/onnx/int8
python finetune/quantize.py eval        # thresholds, golden preds, CIs -> results/quantize_eval.json, pred_qwen_lora_onnx_*.jsonl
for v in torch_gpu torch_cpu onnx_fp32 onnx_int8; do python finetune/quantize.py bench --variant $v --threads 6; done
python finetune/quantize.py bench --variant onnx_int8 --threads 1
python finetune/quantize.py report      # table
python finetune/metrics.py finetune/results/pred_qwen_lora_onnx_fp32.jsonl finetune/results/pred_qwen_lora_onnx_int8.jsonl
```
