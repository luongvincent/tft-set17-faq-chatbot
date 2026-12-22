"""
LoRA-tune Qwen3-0.6B-Base as a binary relevance classifier (question, chunk) -> relevant?

Run from chatbot/ with the finetune venv:
  finetune/venv/Scripts/python finetune/train.py                # train, tune threshold on val, predict golden
  finetune/venv/Scripts/python finetune/train.py --steps 20     # timing smoke test only

Threshold is chosen on the val split (by source chunk), never on the golden pairs.
Outputs: finetune/adapter/ (LoRA weights + threshold.json), finetune/results/pred_qwen_lora.jsonl
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B-Base"
HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "data", "train_pairs.jsonl")
GOLDEN = os.path.join(HERE, "data", "golden_pairs.jsonl")
ADAPTER = os.path.join(HERE, "adapter")
PRED = os.path.join(HERE, "results", "pred_qwen_lora.jsonl")
MAX_LEN = 384


def read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def batches(rows, tok, bs, shuffle=False, seed=0):
    order = list(range(len(rows)))
    if shuffle:
        random.Random(seed).shuffle(order)
    for k in range(0, len(order), bs):
        chunk = [rows[i] for i in order[k:k + bs]]
        # Question first, chunk second; only the chunk is truncated.
        enc = tok([r["question"] for r in chunk], [r["text"] for r in chunk], truncation="only_second",
                  max_length=MAX_LEN, padding=True, return_tensors="pt")
        yield {k2: v.cuda() for k2, v in enc.items()}, torch.tensor([r.get("label", 0) for r in chunk]).cuda()


@torch.no_grad()
def predict(model, tok, rows, bs=16):
    model.eval()
    probs = []
    for enc, _ in batches(rows, tok, bs):
        probs += torch.softmax(model(**enc).logits.float(), -1)[:, 1].tolist()
    model.train()
    return np.array(probs)


def f1_at(probs, labels, t):
    pred = probs >= t
    tp = int((pred & (labels == 1)).sum()); fp = int((pred & (labels == 0)).sum()); fn = int((~pred & (labels == 1)).sum())
    return (2 * tp / (2 * tp + fp + fn)) if tp else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=0, help="stop after N steps (timing smoke test)")
    ap.add_argument("--bs", type=int, default=4, help="micro-batch; effective batch = bs * accum")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()
    torch.manual_seed(0)

    rows = read(TRAIN)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    print(f"train {len(train)} pairs ({sum(r['label'] for r in train)} pos) | val {len(val)} pairs "
          f"({sum(r['label'] for r in val)} pos)")

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2, dtype=torch.float32)
    model.config.pad_token_id = tok.pad_token_id  # required for batch > 1
    # fp32 activations for batch 8 overflowed the 6GB GTX 1060; recompute them in backward instead.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )).cuda()
    model.print_trainable_parameters()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    total = args.steps or args.epochs * ((len(train) + args.bs * args.accum - 1) // (args.bs * args.accum))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * max(0.0, 1 - s / total))

    step, best, t0 = 0, (-1.0, 0.5), time.time()
    vlab = np.array([r["label"] for r in val])
    for epoch in range(args.epochs):
        for micro, (enc, y) in enumerate(batches(train, tok, args.bs, shuffle=True, seed=epoch), 1):
            loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
            (loss / args.accum).backward()
            if micro % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 20 == 0:
                print(f"  step {step}/{total} loss {loss.item():.4f} {(time.time() - t0) / step:.2f}s/step", flush=True)
            if args.steps and step >= args.steps:
                print(f"smoke test done: {(time.time() - t0) / step:.2f}s/step, "
                      f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
                return
        vp = predict(model, tok, val)
        t, f = max(((t, f1_at(vp, vlab, t)) for t in np.arange(0.05, 0.96, 0.05)), key=lambda x: x[1])
        print(f"epoch {epoch + 1}: val F1 {f:.3f} at threshold {t:.2f}")
        if f > best[0]:
            best = (f, float(t))
            model.save_pretrained(ADAPTER)
    json.dump({"threshold": best[1], "val_f1": best[0]}, open(os.path.join(ADAPTER, "threshold.json"), "w"))
    print(f"best val F1 {best[0]:.3f} at threshold {best[1]:.2f}; adapter saved to {ADAPTER}")

    # Golden predictions with the best saved adapter.
    from peft import PeftModel
    base = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2, dtype=torch.float32)
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, ADAPTER).cuda()
    golden = read(GOLDEN)
    t1 = time.time()
    gp = predict(model, tok, golden)
    per_pair_ms = (time.time() - t1) / len(golden) * 1000
    os.makedirs(os.path.dirname(PRED), exist_ok=True)
    with open(PRED, "w", encoding="utf-8") as f:
        for i, p in enumerate(gp):
            f.write(json.dumps({"i": i, "pred": int(p >= best[1]), "prob": round(float(p), 4)}) + "\n")
    print(f"golden predictions -> {PRED} ({per_pair_ms:.1f} ms/pair on GPU, batch 16)")


if __name__ == "__main__":
    main()
