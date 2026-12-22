"""
Score grader predictions against the hand-labelled golden pairs. Standard library only (runs in either venv).

Usage (from chatbot/):  python finetune/metrics.py results/pred_a.jsonl [results/pred_b.jsonl ...]
Each prediction file holds {"i": pair index, "pred": 0|1} and optionally "prob".

Reports per-chunk precision/recall/F1 on the top-3 pairs (the production k), and the CRAG failure that matters
downstream: answerable questions where every top-3 chunk was rejected although one was relevant.
"""

import json
import os
import sys

PAIRS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "golden_pairs.jsonl")
K = 3


def load(path):
    return {r["i"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def score(rows, preds, fallback=False):
    """fallback=True: if a question's top-3 are all rejected, keep its rank-0 chunk (one-line routing baseline)."""
    p = {i: preds[i]["pred"] for i in preds}
    if fallback:
        for q in {r["qid"] for r in rows}:
            idx = [i for i, r in enumerate(rows) if r["qid"] == q and r["rank"] < K]
            if all(p.get(i) == 0 for i in idx):
                p[min(idx, key=lambda i: rows[i]["rank"])] = 1
    idx = [i for i, r in enumerate(rows) if r["rank"] < K and i in p]
    tp = sum(p[i] and rows[i]["label"] for i in idx)
    fp = sum(p[i] and not rows[i]["label"] for i in idx)
    fn = sum((not p[i]) and rows[i]["label"] for i in idx)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    starved = 0  # relevant chunk present in top-3 but grader kept nothing
    for q in {rows[i]["qid"] for i in idx}:
        qi = [i for i in idx if rows[i]["qid"] == q]
        if any(rows[i]["label"] for i in qi) and not any(p[i] for i in qi):
            starved += 1
    return len(idx), prec, rec, f1, starved


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(PAIRS, encoding="utf-8")]
    assert all(r["label"] in (0, 1) for r in rows), "golden pairs are not fully labelled"
    print(f"{'grader':<34} {'pairs':>5} {'prec':>6} {'recall':>6} {'F1':>6} {'starved q':>9}")
    for path in sys.argv[1:]:
        preds = load(path)
        for fb in (False, True):
            n, prec, rec, f1, st = score(rows, preds, fb)
            name = os.path.basename(path).removesuffix(".jsonl") + (" +fallback" if fb else "")
            print(f"{name:<34} {n:>5} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f} {st:>9}")
