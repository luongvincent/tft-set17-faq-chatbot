"""
int8-quantize the LoRA-tuned Qwen3-0.6B relevance grader with ONNX Runtime and measure what it costs.

Run from chatbot/ with the finetune venv (python = finetune/venv/Scripts/python):
  python finetune/quantize.py export     # merge LoRA, export fp32 ONNX, check parity vs PyTorch on val
  python finetune/quantize.py quantize   # dynamic int8 (weights int8), report what got quantized
  python finetune/quantize.py eval       # val-tuned thresholds, golden preds, bootstrap CIs, agreement, determinism
  python finetune/quantize.py bench --variant onnx_int8 --threads 6   # latency + peak memory, one variant per process
  python finetune/quantize.py report     # markdown table from the saved results

Thresholds are tuned on the val split only (same grid and tie-break as train.py), never on golden pairs.
ONNX code paths import neither torch nor transformers, so their memory numbers are what a torch-free server would see.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MODEL = "Qwen/Qwen3-0.6B-Base"
ADAPTER = os.path.join(HERE, "adapter")
ONNX_DIR = os.path.join(HERE, "onnx")
FP32 = os.path.join(ONNX_DIR, "fp32", "model.onnx")
INT8 = os.path.join(ONNX_DIR, "int8", "model.onnx")
RESULTS = os.path.join(HERE, "results")
EVAL_JSON = os.path.join(RESULTS, "quantize_eval.json")
TRAIN = os.path.join(HERE, "data", "train_pairs.jsonl")
GOLDEN = os.path.join(HERE, "data", "golden_pairs.jsonl")
MAX_LEN = 384  # must match train.py
PAD_ID = 151643  # <|endoftext|>, the Qwen tokenizer's pad token
THRESHOLD = json.load(open(os.path.join(ADAPTER, "threshold.json")))["threshold"]  # 0.7000000000000001, from val
VARIANTS = ["torch_gpu", "torch_cpu", "onnx_fp32", "onnx_int8"]


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def val_rows():
    return [r for r in read(TRAIN) if r["split"] == "val"]


# ── torch-free ONNX path ──────────────────────────────────────────────────────

def fast_tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json"))
    tok.enable_truncation(MAX_LEN, strategy="only_second")
    tok.enable_padding(pad_id=PAD_ID, pad_token="<|endoftext|>")  # right padding, as in train.py
    return tok


def encode(tok, pairs):
    enc = tok.encode_batch(pairs)
    return {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}


def ort_session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def softmax1(logits):
    z = np.exp(logits - logits.max(-1, keepdims=True))
    return z[:, 1] / z.sum(-1)


def onnx_predict(sess, tok, pairs, bs=1):
    """Returns (logits, P(relevant)) for each (question, chunk) pair."""
    out = [sess.run(["logits"], encode(tok, pairs[k:k + bs]))[0] for k in range(0, len(pairs), bs)]
    logits = np.concatenate(out).astype(np.float64)
    return logits, softmax1(logits)


# ── PyTorch path ──────────────────────────────────────────────────────────────

def torch_model(device, merged=False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2, dtype=torch.float32)
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, ADAPTER)
    if merged:
        model = model.merge_and_unload()
    return tok, model.to(device).eval()


def torch_predict(model, tok, pairs, bs=1):
    import torch
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for k in range(0, len(pairs), bs):
            chunk = pairs[k:k + bs]
            enc = tok([q for q, _ in chunk], [c for _, c in chunk], truncation="only_second", max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(dev)
            out.append(model(**enc).logits.float().cpu().numpy())
    logits = np.concatenate(out).astype(np.float64)
    return logits, softmax1(logits)


# ── export ────────────────────────────────────────────────────────────────────

def cmd_export(args):
    import torch
    torch.set_num_threads(args.threads)
    val = val_rows()
    pairs = [(r["question"], r["text"]) for r in val]

    tok, peft_model = torch_model("cpu")
    peft_logits, _ = torch_predict(peft_model, tok, pairs[:20])
    merged = peft_model.merge_and_unload().eval()
    merged_logits, _ = torch_predict(merged, tok, pairs[:20])
    d = np.abs(peft_logits - merged_logits).max()
    print(f"merge check (20 val pairs): max |logit diff| PEFT vs merged = {d:.2e}")
    assert d < 1e-3, "merge_and_unload changed the model"

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits

    # Trace with a padded batch of 2 of different lengths so batch, seq and last-non-pad pooling stay dynamic.
    ex = tok([q for q, _ in pairs[:2]], [c for _, c in pairs[:2]], truncation="only_second", max_length=MAX_LEN,
             padding=True, return_tensors="pt")
    assert (ex["attention_mask"] == 0).any(), "example batch should contain padding"
    os.makedirs(os.path.dirname(FP32), exist_ok=True)
    t0 = time.time()
    torch.onnx.export(Logits(merged), (ex["input_ids"], ex["attention_mask"]), FP32, dynamo=True,
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    "logits": {0: "batch"}}, external_data=True)
    print(f"exported {FP32} in {time.time() - t0:.0f}s")

    # Parity on all val pairs: batch 1, and padded batch 3 (CRAG grades top-3 together).
    ref, ref_p = torch_predict(merged, tok, pairs)
    del merged, peft_model
    ftok = fast_tokenizer()
    for q, c in pairs + [(r["question"], r["text"]) for r in read(GOLDEN)]:
        a = tok(q, c, truncation="only_second", max_length=MAX_LEN)["input_ids"]
        assert ftok.encode(q, c).ids == a, "tokenizers ids differ from AutoTokenizer"
    print("tokenizers ids == AutoTokenizer ids on all val + golden pairs")
    sess = ort_session(FP32, args.threads)
    report = {}
    for bs in (1, 3):
        lg, p = onnx_predict(sess, ftok, pairs, bs)
        report[f"bs{bs}"] = {"max_abs_logit_diff": float(np.abs(lg - ref).max()),
                             "max_abs_prob_diff": float(np.abs(p - ref_p).max()),
                             "pred_match": int(((p >= THRESHOLD) == (ref_p >= THRESHOLD)).sum()), "n": len(pairs)}
        print(f"ONNX fp32 vs merged PyTorch fp32 (CPU), val, batch {bs}: {report[f'bs{bs}']}")
    json.dump({"merge_check_max_abs_logit_diff": float(d), "onnx_vs_torch_val": report},
              open(os.path.join(RESULTS, "quantize_parity.json"), "w"), indent=1)


# ── quantize ──────────────────────────────────────────────────────────────────

def dir_mb(path):
    d = os.path.dirname(path)
    return sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d)) / 2**20


def cmd_quantize(args):
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    os.makedirs(os.path.dirname(INT8), exist_ok=True)
    t0 = time.time()
    quantize_dynamic(FP32, INT8, weight_type=QuantType.QInt8, use_external_data_format=True)
    print(f"quantized -> {INT8} in {time.time() - t0:.0f}s")
    m = onnx.load(INT8)
    by_dtype = {}
    for t in m.graph.initializer:
        name = onnx.TensorProto.DataType.Name(t.data_type)
        n = int(np.prod(t.dims)) if t.dims else 1
        by_dtype[name] = by_dtype.get(name, 0) + n
    ops = {}
    for node in m.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    print("initializer elements by dtype:", by_dtype)
    print("quantized/related ops:", {k: v for k, v in ops.items() if k in
                                     ("MatMulInteger", "DynamicQuantizeLinear", "MatMul", "Gather", "DequantizeLinear")})
    print(f"size on disk: fp32 {dir_mb(FP32):.0f} MB, int8 {dir_mb(INT8):.0f} MB")


# ── eval ──────────────────────────────────────────────────────────────────────

def tune(probs, labels):
    from train import f1_at  # same grid and tie-break (first max) as train.py
    return max(((float(t), f1_at(probs, labels, t)) for t in np.arange(0.05, 0.96, 0.05)), key=lambda x: x[1])


def question_counts(rows, pred):
    """(tp, fp, fn) per answerable question on top-3 pairs, for the pooled-F1 bootstrap."""
    qs = sorted({r["qid"] for r in rows})
    c = np.zeros((len(qs), 3))
    for i, r in enumerate(rows):
        if r["rank"] < 3:
            q = qs.index(r["qid"])
            c[q] += (pred[i] and r["label"], pred[i] and not r["label"], (not pred[i]) and r["label"])
    return c


def pooled_f1(c):
    return 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])


def boot_idx(n, iters=10_000, seed=0):
    # benchmark/ablate.py's _paired_ci resampling recipe, applied to pooled F1 (reproduces the README's v2 − 20b CI).
    return np.random.default_rng(seed).choice(n, (iters, n))


def paired_f1_ci(ca, cb):
    s = boot_idx(len(ca))
    d = pooled_f1(ca[s].sum(1)) - pooled_f1(cb[s].sum(1))
    return float(pooled_f1(ca.sum(0)) - pooled_f1(cb.sum(0))), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def f1_ci(c):
    f = pooled_f1(c[boot_idx(len(c))].sum(1))
    return float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))


def cmd_eval(args):
    import torch
    from metrics import score
    torch.set_num_threads(args.threads)
    val, golden = val_rows(), read(GOLDEN)
    vpairs, gpairs = [(r["question"], r["text"]) for r in val], [(r["question"], r["text"]) for r in golden]
    vlab = np.array([r["label"] for r in val])
    probs = {}  # variant -> {"val": [...], "golden": [...]}, all at batch 1 like grade_doc

    tok, model = torch_model("cuda")
    probs["torch_gpu"] = {s: torch_predict(model, tok, p)[1] for s, p in (("val", vpairs), ("golden", gpairs))}
    model = model.cpu()
    torch.cuda.empty_cache()
    probs["torch_cpu"] = {s: torch_predict(model, tok, p)[1] for s, p in (("val", vpairs), ("golden", gpairs))}
    del model
    ftok = fast_tokenizer()
    for name, path in (("onnx_fp32", FP32), ("onnx_int8", INT8)):
        sess = ort_session(path, args.threads)
        probs[name] = {s: onnx_predict(sess, ftok, p)[1] for s, p in (("val", vpairs), ("golden", gpairs))}
        del sess
    # Determinism: a fresh int8 session must give bit-identical probabilities.
    sess = ort_session(INT8, args.threads)
    rerun = {s: onnx_predict(sess, ftok, p)[1] for s, p in (("val", vpairs), ("golden", gpairs))}
    deterministic = all(np.array_equal(rerun[s], probs["onnx_int8"][s]) for s in rerun)
    del sess

    stored = {r["i"]: r for r in read(os.path.join(RESULTS, "pred_qwen_lora.jsonl"))}
    out = {"threads": args.threads, "int8_deterministic": deterministic, "variants": {},
           "torch_gpu_bs1_vs_stored_bs16": {
               "max_abs_prob_diff": float(max(abs(stored[i]["prob"] - p) for i, p in enumerate(probs["torch_gpu"]["golden"]))),
               "pred_match_at_0.70": sum(stored[i]["pred"] == int(p >= THRESHOLD) for i, p in enumerate(probs["torch_gpu"]["golden"]))}}
    preds, counts = {}, {}
    for v in VARIANTS:
        t_val, f_val = tune(probs[v]["val"], vlab)
        res = {"val_threshold": t_val, "val_f1": f_val}
        for tag, t in (("tuned", t_val), ("at_0.70", THRESHOLD)):
            p = {i: {"pred": int(x >= t)} for i, x in enumerate(probs[v]["golden"])}
            for fb in (False, True):
                n, prec, rec, f1, st = score(golden, p, fb)
                res[f"{tag}{'_fallback' if fb else ''}"] = {"precision": prec, "recall": rec, "f1": f1, "starved": st}
        preds[v] = (probs[v]["golden"] >= t_val).astype(int)
        counts[v] = question_counts(golden, preds[v])
        res["f1_ci"] = f1_ci(counts[v])
        out["variants"][v] = res
        print(f"{v:<10} val t={t_val:.2f} (val F1 {f_val:.3f}) golden: {res['tuned']} | at 0.70: {res['at_0.70']}")

    gpt = {r["i"]: r["pred"] for r in read(os.path.join(RESULTS, "pred_gptoss20b.jsonl"))}
    c_gpt = question_counts(golden, [gpt[i] for i in range(len(golden))])
    top3 = np.array([r["rank"] < 3 for r in golden])
    out["paired_f1_ci"] = {"onnx_int8 - torch_gpu": paired_f1_ci(counts["onnx_int8"], counts["torch_gpu"]),
                           "onnx_int8 - onnx_fp32": paired_f1_ci(counts["onnx_int8"], counts["onnx_fp32"]),
                           "onnx_fp32 - torch_gpu": paired_f1_ci(counts["onnx_fp32"], counts["torch_gpu"]),
                           "onnx_int8 - gptoss20b": paired_f1_ci(counts["onnx_int8"], c_gpt)}
    out["agreement_top3"] = {f"onnx_int8 vs {ref}": {
        "pred_match_pct": float((preds["onnx_int8"][top3] == preds[ref][top3]).mean() * 100),
        "pred_match_pct_at_0.70": float(((probs["onnx_int8"]["golden"][top3] >= THRESHOLD)
                                         == (probs[ref]["golden"][top3] >= THRESHOLD)).mean() * 100),
        "mean_abs_prob_diff": float(np.abs(probs["onnx_int8"]["golden"] - probs[ref]["golden"])[top3].mean()),
        "max_abs_prob_diff": float(np.abs(probs["onnx_int8"]["golden"] - probs[ref]["golden"])[top3].max())}
        for ref in ("torch_gpu", "onnx_fp32")}
    out["probs"] = {v: {s: [round(float(x), 6) for x in probs[v][s]] for s in probs[v]} for v in probs}
    for v, fname in (("onnx_fp32", "pred_qwen_lora_onnx_fp32.jsonl"), ("onnx_int8", "pred_qwen_lora_onnx_int8.jsonl")):
        with open(os.path.join(RESULTS, fname), "w", encoding="utf-8") as f:
            for i, p in enumerate(probs[v]["golden"]):
                f.write(json.dumps({"i": i, "pred": int(preds[v][i]), "prob": round(float(p), 4)}) + "\n")
    json.dump(out, open(EVAL_JSON, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("int8_deterministic", "torch_gpu_bs1_vs_stored_bs16", "paired_f1_ci",
                                          "agreement_top3")}, indent=1))


# ── bench (one variant per process, so peak memory is that variant's alone) ────

def cmd_bench(args):
    import psutil
    proc = psutil.Process()
    golden = [r for r in read(GOLDEN) if r["rank"] < 3]
    groups = {}
    for r in golden:
        groups.setdefault(r["qid"], []).append((r["question"], r["text"]))
    batches = {1: [[p] for g in groups.values() for p in g], 3: list(groups.values())}

    if args.variant.startswith("onnx"):
        tok = fast_tokenizer()
        sess = ort_session(FP32 if args.variant == "onnx_fp32" else INT8, args.threads)
        run = lambda b: softmax1(sess.run(["logits"], encode(tok, b))[0])  # noqa: E731
        sync = lambda: None  # noqa: E731
        assert "torch" not in sys.modules, "torch got imported; memory number would be inflated"
    else:
        import torch
        torch.set_num_threads(args.threads)
        dev = "cuda" if args.variant == "torch_gpu" else "cpu"
        tok, model = torch_model(dev)

        def run(b):
            with torch.no_grad():
                enc = tok([q for q, _ in b], [c for _, c in b], truncation="only_second", max_length=MAX_LEN,
                          padding=True, return_tensors="pt").to(dev)
                return torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu()
        sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    rss_loaded = proc.memory_info().rss / 2**20

    res = {"variant": args.variant, "threads": args.threads, "rss_after_load_mb": rss_loaded}
    for bs, bl in batches.items():
        for k in range(args.warmup):
            run(bl[k % len(bl)])
        sync()
        ts = []
        for k in range(args.calls):
            t0 = time.perf_counter()
            run(bl[k % len(bl)])
            sync()
            ts.append((time.perf_counter() - t0) * 1000)
        res[f"bs{bs}"] = {"p50_ms_per_call": float(np.percentile(ts, 50)), "p95_ms_per_call": float(np.percentile(ts, 95)),
                          "p50_ms_per_pair": float(np.percentile(ts, 50)) / bs, "calls": args.calls}
    mi = proc.memory_info()
    res["peak_mb"] = getattr(mi, "peak_wset", mi.rss) / 2**20  # Windows peak working set (not Linux RSS)
    if args.variant == "torch_gpu":
        res["cuda_max_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
    res["torch_imported"] = "torch" in sys.modules
    print(json.dumps(res))
    json.dump(res, open(os.path.join(RESULTS, f"quantize_bench_{args.variant}_t{args.threads}.json"), "w"), indent=1)


# ── report ────────────────────────────────────────────────────────────────────

def cmd_report(args):
    ev = json.load(open(EVAL_JSON))
    size = {"onnx_fp32": dir_mb(FP32), "onnx_int8": dir_mb(INT8)}
    print("| Variant | val thr | P | R | F1 | starved | F1 +fallback | starved +fallback | F1 at 0.70 | "
          "size MB | b1 p50/p95 ms | b3 p50/p95 ms (per call) | peak mem MB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for v in VARIANTS:
        r = ev["variants"][v]
        b = {}
        path = os.path.join(RESULTS, f"quantize_bench_{v}_t{ev['threads']}.json")
        if os.path.exists(path):
            b = json.load(open(path))
        lat = lambda k: f"{b[k]['p50_ms_per_call']:.0f} / {b[k]['p95_ms_per_call']:.0f}" if k in b else "–"  # noqa: E731
        t, fb = r["tuned"], r["tuned_fallback"]
        print(f"| {v} | {r['val_threshold']:.2f} | {t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} | "
              f"{t['starved']} | {fb['f1']:.3f} | {fb['starved']} | {r['at_0.70']['f1']:.3f} | "
              f"{size.get(v, float('nan')):.0f} | {lat('bs1')} | {lat('bs3')} | {b.get('peak_mb', float('nan')):.0f} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "quantize", "eval", "bench", "report"])
    ap.add_argument("--variant", choices=VARIANTS, default="onnx_int8")
    ap.add_argument("--threads", type=int, default=6, help="intra-op threads (Ryzen 5 2600: 6 physical cores)")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--calls", type=int, default=240)
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    {"export": cmd_export, "quantize": cmd_quantize, "eval": cmd_eval, "bench": cmd_bench, "report": cmd_report}[a.cmd](a)
