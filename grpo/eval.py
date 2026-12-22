"""
Score models on the held-out comps. Run from chatbot/ after grpo/train.py has produced adapters:

  finetune/venv/Scripts/python grpo/eval.py                  # base, sft, grpo (whichever adapters exist) + baselines
  finetune/venv/Scripts/python grpo/eval.py --selftest

Greedy decoding. Metrics: accuracy (picked the item with the best placement), accuracy on "hard" prompts (where the comp's
best item differs from the global ranking, so only comp-specific reasoning can win), invalid-answer rate. 95% CIs are a
bootstrap over comps, not prompts, because prompts from one comp are strongly correlated. Predictions are cached in
data/raw/grpo/preds_<name>.json.
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rewards import parse  # noqa: E402

DATA = os.path.join("data", "raw", "grpo")
MODEL = "Qwen/Qwen3-0.6B"


def bootstrap(rows, stat, n=2000, seed=0):
    """95% CI of stat(rows) resampling whole comps. Returns (point, lo, hi)."""
    by = {}
    for r in rows:
        by.setdefault(r["comp"], []).append(r)
    comps, rng, vals = list(by.values()), random.Random(seed), []
    for _ in range(n):
        vals.append(stat([r for c in rng.choices(comps, k=len(comps)) for r in c]))
    vals.sort()
    return stat(rows), vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def acc(rows, key="ok"):
    return sum(r[key] for r in rows) / len(rows) if rows else 0.0


def paired(rows_a, rows_b, n=2000, seed=0):
    """CI of accuracy(a) - accuracy(b) on the same prompts, bootstrapped over comps."""
    merged = [{"comp": a["comp"], "d": a["ok"] - b["ok"]} for a, b in zip(rows_a, rows_b)]
    return bootstrap(merged, lambda rs: sum(r["d"] for r in rs) / len(rs), n, seed)


def generate(name, rows):
    path = os.path.join(DATA, f"preds_{name}.json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    if name != "base":
        model = PeftModel.from_pretrained(model, os.path.join(DATA, "runs", name))
    model.cuda().eval()
    texts = [tok.apply_chat_template([{"role": "system", "content": "You are a Teamfight Tactics expert. Be brief."},
                                      {"role": "user", "content": r["prompt"]}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    outs = []
    for i in range(0, len(texts), 8):
        enc = tok(texts[i:i + 8], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=96, do_sample=False)
        outs += tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    del model
    torch.cuda.empty_cache()
    json.dump(outs, open(path, "w", encoding="utf-8"))
    return outs


def scored(rows, outs):
    res = []
    for r, o in zip(rows, outs):
        pick = parse(o)
        res.append({"comp": r["comp"], "hard": r["hard"], "ok": pick == r["best"], "invalid": pick is None})
    return res


def line(name, res):
    a, lo, hi = bootstrap(res, acc)
    h, hlo, hhi = bootstrap([r for r in res if r["hard"]], acc)
    inv = acc(res, "invalid")
    print(f"{name:<16} acc {a:.3f} [{lo:.3f}, {hi:.3f}]   hard acc {h:.3f} [{hlo:.3f}, {hhi:.3f}]   invalid {inv:.1%}")


def selftest():
    rows = [{"comp": c, "ok": v} for c in "ab" for v in (1, 0, 1, 1)]
    p, lo, hi = bootstrap(rows, acc, n=200)
    assert p == 0.75 and lo <= p <= hi
    same = paired(rows, rows, n=100)
    assert same == (0.0, 0.0, 0.0)
    r = scored([{"comp": "a", "hard": True, "best": 1}], ["thinking <answer>B</answer>"])[0]
    assert r["ok"] and not r["invalid"]
    assert scored([{"comp": "a", "hard": False, "best": 1}], ["no tag"])[0]["invalid"]
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    rows = [json.loads(line_) for line_ in open(os.path.join(DATA, "test.jsonl"), encoding="utf-8")]
    n_comps = len({r["comp"] for r in rows})
    print(f"{len(rows)} held-out prompts from {n_comps} comps ({sum(r['hard'] for r in rows)} hard)\n")
    results = {
        "random": [{"comp": r["comp"], "hard": r["hard"], "ok": 1 / 3, "invalid": 0} for r in rows],
        "global ranking": [{"comp": r["comp"], "hard": r["hard"], "ok": not r["hard"], "invalid": 0} for r in rows],
    }
    for name in ("base", "sft", "grpo", "grpo_sft"):
        if name == "base" or os.path.isdir(os.path.join(DATA, "runs", name)):
            results[name] = scored(rows, generate(name, rows))
    for name, res in results.items():
        line(name, res)
    for g in [k for k in ("grpo", "grpo_sft") if k in results]:
        for other in [k for k in ("global ranking", "sft", "base") if k in results]:
            d, lo, hi = paired(results[g], results[other])
            print(f"{g} minus {other:<14} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  {'(CI excludes 0)' if lo > 0 or hi < 0 else '(CI includes 0)'}")


if __name__ == "__main__":
    main()
