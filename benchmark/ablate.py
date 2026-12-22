"""
Ablation: plain RAG vs CRAG x top-k (3, 5) on the 30-question golden set, scored with RAGAS.

Resumable in three stages (each skips work already saved in benchmark/results/):
  run    - pipeline answers + contexts  -> runs.jsonl   (gpt-oss-120b gen, gpt-oss-20b grader)
  judge  - RAGAS per (config, question, metric) -> scores.jsonl (qwen3.8-27b judge)
  report - means, valid n, paired bootstrap CIs -> report.md

Judge is a different model family from the grader/generator so it isn't grading its own outputs.
Contexts scored = what the generator actually saw (CRAG: post-grader chunks; RAG: top-k above 0.3).

Usage (from chatbot/):  python benchmark/ablate.py [run|judge|report|all] [--n N]
"""

import argparse
import asyncio
import json
import math
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dotenv import load_dotenv

load_dotenv()

import importlib.util

# Loaded by path: benchmark/benchmark.py shadows the folder name, and "evaluate" clashes with pip packages.
_spec = importlib.util.spec_from_file_location("tft_evaluate", os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate.py"))
_evaluate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_evaluate)
GOLDEN_SET = _evaluate.GOLDEN_SET
ANSWERABLE = [i for i, g in enumerate(GOLDEN_SET) if g.get("answerable", True)]

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RUNS = os.path.join(RESULTS_DIR, "runs.jsonl")
SCORES = os.path.join(RESULTS_DIR, "scores.jsonl")
REPORT = os.path.join(RESULTS_DIR, "report.md")
ABSTENTION = os.path.join(RESULTS_DIR, "abstention.json")

CONFIGS = {  # name -> (pipeline, top_k)
    "crag_k3": ("crag", 3),  # production config = baseline
    "crag_k5": ("crag", 5),
    "rag_k3": ("rag", 3),
    "rag_k5": ("rag", 5),
    "crag_k3_lora": ("crag_lora", 3),  # CRAG with only the per-chunk grader swapped to finetune/lora_grader.py
}
BASELINE = "crag_k3"
# New config first, then the headline pair: quota is ~200K tokens/day.
JUDGE_ORDER = ["crag_k3_lora", "crag_k3", "rag_k3", "crag_k5", "rag_k5"]
METRICS = ["Faithfulness", "ContextPrecision", "ContextRecall"]
JUDGE_MODEL = "qwen/qwen3.8-27b"
NO_CONTEXT = "No relevant context retrieved for this question."  # same placeholder as evaluate.py
FALLBACK_PREFIX = "I don't have enough Set 17 data"


class DailyQuotaExhausted(Exception):
    pass


def _check_quota(exc: Exception):
    msg = str(exc).lower()
    if "per day" in msg or "(rpd)" in msg or "(tpd)" in msg:
        raise DailyQuotaExhausted(str(exc)[:300]) from exc


def _load(path, key):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {key(r): r for r in map(json.loads, f) if r}


def _append(path, row):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ── Stage 1: pipeline runs ───────────────────────────────────────────────────

def stage_run(n):
    from retrieval.graph import build_graph
    from retrieval.retrieve import answer_with_context, get_index

    done = _load(RUNS, lambda r: (r["config"], r["qid"]))
    index = get_index()
    graphs = {}

    def graph_for(pipeline, k):
        if (pipeline, k) not in graphs:
            kw = {}
            if pipeline == "crag_lora":  # needs the finetune venv (CUDA torch + peft)
                from finetune.lora_grader import grade_doc
                kw["grade_doc"] = grade_doc
            graphs[(pipeline, k)] = build_graph(index, top_k=k, **kw)
        return graphs[(pipeline, k)]

    for config, (pipeline, k) in CONFIGS.items():
        for qid, item in enumerate(GOLDEN_SET[:n]):
            if (config, qid) in done:
                continue
            q = item["question"]
            t0 = time.monotonic()
            try:
                if pipeline == "rag":
                    ans, contexts = answer_with_context(q, index, n=k)
                    meta = {"retries": 0, "n_retrieved": k, "n_relevant": len(contexts)}
                else:
                    s = graph_for(pipeline, k).invoke({"question": q, "documents": [], "relevant_documents": [],
                                          "answer": "", "hallucination": "", "retries": 0})
                    ans, contexts = s["answer"], s["relevant_documents"]
                    meta = {"retries": s["retries"], "n_retrieved": len(s["documents"]),
                            "n_relevant": len(contexts), "hallucination_check": s["hallucination"]}
            except Exception as exc:
                _check_quota(exc)
                raise
            row = {"config": config, "qid": qid, "question": q, "reference": item["ground_truth"],
                   "answer": ans, "contexts": contexts or [NO_CONTEXT],
                   "fallback": ans.strip().startswith(FALLBACK_PREFIX),
                   "seconds": round(time.monotonic() - t0, 1), **meta}
            _append(RUNS, row)
            print(f"  run {config} q{qid:02d} relevant={meta['n_relevant']} retries={meta['retries']} "
                  f"fallback={row['fallback']} {row['seconds']}s", flush=True)


# ── Stage 2: RAGAS judging ───────────────────────────────────────────────────

def stage_judge():
    from langchain_groq import ChatGroq
    from ragas import SingleTurnSample
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import ContextPrecision, ContextRecall, Faithfulness
    from ragas.run_config import RunConfig

    judge = LangchainLLMWrapper(
        ChatGroq(model=JUDGE_MODEL, temperature=0, max_retries=10, reasoning_effort="none", max_tokens=4096),
        run_config=RunConfig(max_workers=1, max_retries=10, max_wait=60, timeout=180),
    )
    metrics = {"Faithfulness": Faithfulness(llm=judge), "ContextPrecision": ContextPrecision(llm=judge),
               "ContextRecall": ContextRecall(llm=judge)}

    runs = _load(RUNS, lambda r: (r["config"], r["qid"]))
    scored = _load(SCORES, lambda r: (r["config"], r["qid"], r["metric"]))
    # Reference comes from GOLDEN_SET, not runs.jsonl: references were corrected after the runs (see golden_audit.md).
    todo = [(c, q) for c in JUDGE_ORDER for q in ANSWERABLE if (c, q) in runs]
    for config, qid in todo:
        r = runs[(config, qid)]
        sample = SingleTurnSample(user_input=r["question"], response=r["answer"],
                                  retrieved_contexts=r["contexts"], reference=GOLDEN_SET[qid]["ground_truth"])
        for name, metric in metrics.items():
            prev = scored.get((config, qid, name))
            if prev is not None and prev["score"] is not None:
                continue
            score, err = None, None
            for _ in range(3):  # NaN usually means a malformed judge reply; resample
                try:
                    val = asyncio.run(metric.single_turn_ascore(sample))
                except Exception as exc:
                    _check_quota(exc)
                    err = str(exc)[:200]
                    continue
                if val is not None and not math.isnan(val):
                    score, err = float(val), None
                    break
                err = "nan"
            _append(SCORES, {"config": config, "qid": qid, "metric": name, "score": score, "error": err})
            print(f"  judge {config} q{qid:02d} {name}={score}", flush=True)


# ── Stage 3: report ──────────────────────────────────────────────────────────

def _paired_ci(a, b, iters=10_000, seed=0):
    """95% bootstrap CI of mean(a - b) over questions scored in both."""
    d = np.array([x - y for x, y in zip(a, b) if x is not None and y is not None])
    if len(d) < 2:
        return float("nan"), float("nan"), float("nan"), len(d)
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, (iters, len(d))).mean(axis=1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), len(d)


def stage_report(n):
    runs = _load(RUNS, lambda r: (r["config"], r["qid"]))
    scores = _load(SCORES, lambda r: (r["config"], r["qid"], r["metric"]))
    qids = [q for q in ANSWERABLE if q < n]
    oos = [q for q in range(n) if q not in ANSWERABLE]

    def col(config, metric):
        return [(scores.get((config, q, metric)) or {}).get("score") for q in qids]

    lines = [f"# Ablation report ({len(qids)} answerable questions; {len(oos)} out-of-scope scored on abstention)", "",
             "Generator gpt-oss-120b · grader gpt-oss-20b · RAGAS judge qwen3.8-27b · single run, temperature 0", "",
             "| Config | Faithfulness | Context Precision | Context Recall | Fallbacks | Avg chunks to generator | Rewrites |",
             "|---|---|---|---|---|---|---|"]
    for config in CONFIGS:
        rs = [runs[(config, q)] for q in qids if (config, q) in runs]
        cells = []
        for m in METRICS:
            vals = [v for v in col(config, m) if v is not None]
            cells.append(f"{np.mean(vals):.3f} (n={len(vals)})" if vals else "–")
        fb = sum(r["fallback"] for r in rs)
        chunks = np.mean([r["n_relevant"] for r in rs]) if rs else float("nan")
        rw = sum(r["retries"] > 0 for r in rs)
        lines.append(f"| {config} | {' | '.join(cells)} | {fb}/{len(rs)} | {chunks:.2f} | {rw}/{len(rs)} |")

    # Abstention: verdicts recorded by hand in abstention.json against a rule fixed before reading answers.
    abst = json.load(open(ABSTENTION, encoding="utf-8")) if os.path.exists(ABSTENTION) else {}
    lines += ["", f"## Abstention on out-of-scope questions (q{', q'.join(map(str, oos))})", "",
              "Pass = does not assert a Set 17 mechanic, unit or stat for something absent from the data.", "",
              "| Config | Passed | Answerable questions where every chunk was rejected |", "|---|---|---|"]
    for config in CONFIGS:
        v = abst.get(config, {})
        passed = sum(v.get(str(q)) is True for q in oos)
        rejected = sum(runs[(config, q)]["n_relevant"] == 0 for q in qids if (config, q) in runs)
        lines.append(f"| {config} | {passed}/{len(oos)} | {rejected}/{len(qids)} |")

    lines += ["", "## Paired differences, 95% bootstrap CI (10k resamples)", "",
              "| Comparison | Metric | Δ mean | 95% CI | paired n |", "|---|---|---|---|---|"]
    for a, b in [("crag_k3_lora", "crag_k3"), ("crag_k3_lora", "rag_k3"), ("crag_k3", "rag_k3"),
                 ("crag_k5", "rag_k5"), ("crag_k5", "crag_k3"), ("rag_k5", "rag_k3")]:
        for m in METRICS:
            d, lo, hi, k = _paired_ci(col(a, m), col(b, m))
            flag = " *" if lo > 0 or hi < 0 else ""
            lines.append(f"| {a} − {b} | {m} | {d:+.3f}{flag} | [{lo:+.3f}, {hi:+.3f}] | {k} |")
    lines += ["", "\\* CI excludes 0. Faithfulness on fallback answers is judged against the no-context placeholder."]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default="all", choices=["run", "judge", "report", "all"])
    ap.add_argument("--n", type=int, default=len(GOLDEN_SET))
    args = ap.parse_args()
    try:
        if args.stage in ("run", "all"):
            stage_run(args.n)
        if args.stage in ("judge", "all"):
            stage_judge()
        if args.stage in ("report", "all"):
            stage_report(args.n)
    except DailyQuotaExhausted as exc:
        print(f"\nSTOPPED: Groq daily quota hit, progress saved. Re-run the same command after reset.\n{exc}")
        sys.exit(2)
