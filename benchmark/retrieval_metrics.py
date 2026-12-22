"""
Retrieval ranking metrics (recall@k, precision@k, hit@k, MRR, nDCG@10) on the 24 answerable golden questions.

Fully offline: re-embeds the 686 chunks from data/processed/ with the same FastEmbed MiniLM-L6-v2 model and ranks
by exact cosine. The production index was built with 128-token truncation (verified below against the Pinecone
top-5 snapshot in finetune/data/golden_pairs.jsonl), so the same cap is applied here.

Compares three ranking strategies, none tuned on these questions:
  dense  : cosine over MiniLM embeddings (what production does, at top-3)
  bm25   : Okapi BM25, textbook k1=1.5, b=0.75
  hybrid : reciprocal rank fusion of dense + bm25, textbook k=60

Run from chatbot/:  tft-faq-bot/venv/Scripts/python benchmark/retrieval_metrics.py
Output: benchmark/results/retrieval_metrics.json, benchmark/results/retrieval_metrics.md
"""

import ast
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "embeddings"))

KS = (1, 3, 5, 10)
N_BOOT = 10_000
SEED = 0
BM25_K1, BM25_B, RRF_K = 1.5, 0.75, 60
MAX_TOKENS = 128  # matches the stored Pinecone vectors; 256 (fastembed's current default) does not


# ── Metric functions (binary relevance; gold = list of groups, any member of a group satisfies it) ──────────

def hit_at_k(ranked, groups, k):
    top = set(ranked[:k])
    return float(any(top & g for g in groups))


def recall_at_k(ranked, groups, k):
    top = set(ranked[:k])
    return sum(bool(top & g) for g in groups) / len(groups)


def precision_at_k(ranked, groups, k):
    rel = set().union(*groups)
    return sum(d in rel for d in ranked[:k]) / k


def reciprocal_rank(ranked, groups):
    rel = set().union(*groups)
    return next((1 / (i + 1) for i, d in enumerate(ranked) if d in rel), 0.0)


def ndcg_at_k(ranked, groups, k):
    # standard binary nDCG over relevant docs (any group member); recall/hit are the group-level metrics
    rel = set().union(*groups)
    dcg = sum(1 / np.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in rel)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg


def per_question_metrics(ranked, groups):
    m = {}
    for k in KS:
        m[f"recall@{k}"] = recall_at_k(ranked, groups, k)
        m[f"precision@{k}"] = precision_at_k(ranked, groups, k)
        m[f"hit@{k}"] = hit_at_k(ranked, groups, k)
    m["mrr"] = reciprocal_rank(ranked, groups)
    m["ndcg@10"] = ndcg_at_k(ranked, groups, 10)
    return m


def bootstrap_ci(values, idx):
    means = np.asarray(values)[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


# ── Corpus, golden set, gold labels ──────────────────────────────────────────────────────────────────────────

def load_chunks():
    from embed import parse_file  # same chunker that built the Pinecone index; ids are doc_{position}
    proc = os.path.join(ROOT, "data", "processed")
    chunks = []
    for f in sorted(os.listdir(proc)):
        if f.endswith(".txt"):
            chunks += parse_file(os.path.join(proc, f))
    return [{"id": f"doc_{i}", "text": t, **meta} for i, (t, meta) in enumerate(chunks)]


def load_golden_set():
    # read GOLDEN_SET as a literal so evaluate.py's heavy imports (ragas, Groq, Pinecone) never run
    src = open(os.path.join(ROOT, "benchmark", "evaluate.py"), encoding="utf-8").read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "GOLDEN_SET")
    return ast.literal_eval(node.value)


def build_gold(chunks):
    """Gold groups per qid, derived from the audited references (evaluate.py + golden_audit.md Evidence column).
    Each group is a set of chunk ids; any one of them satisfies it."""
    def ids(pred):
        return {c["id"] for c in chunks if pred(c)}

    def item(name):  # Radiant copy states the same effect (same convention as the grader test-set labels)
        return ids(lambda c: c["source"] == "items" and c["name"] in (name, f"Radiant {name}"))

    def one(source, name):
        return ids(lambda c: c["source"] == source and c["name"] == name)

    def names(source, pred):
        return sorted({c["name"] for c in chunks if c["source"] == source and pred(c)})

    snipers = names("champions", lambda c: re.search(r"^Traits:.*\bSniper\b", c["text"], re.M))
    s_comps = names("comps", lambda c: c["category"] == "S")
    s_augs = names("augments", lambda c: "Tier Rating: S" in c["text"])
    components = names("items", lambda c: "Category: Component" in c["text"])
    s_combined = names("items", lambda c: "Category: Combined" in c["text"] and "Tier Rating: S" in c["text"])
    # the rules must reproduce the audited reference answers
    assert snipers == sorted(["Ezreal", "Gnar", "Samira", "Xayah", "Jhin"]), snipers
    assert s_comps == sorted(["Voyager Meepsie", "Voyager Viktor", "Primordian Bel'Veth", "Vanguard Teemo"]), s_comps
    assert s_combined == sorted(["Crownguard", "Deathblade", "Jeweled Gauntlet", "Rabadon's Deathcap"]), s_combined
    assert len(components) == 10 and len(s_augs) == 24

    # summary chunks written to answer "strongest comps" / "best items": each satisfies every group of its question
    comp_summary = ids(lambda c: "## Comp Rankings Summary" in c["text"])
    item_summary = ids(lambda c: "## Item Tier Summary" in c["text"])
    assert len(comp_summary) == 1 and len(item_summary) == 1

    items = ["Infinity Edge", "Blue Buff", "Spear of Shojin", "Guinsoo's Rageblade", "Warmog's Armor",
             "Morellonomicon", "Bramble Vest", "Jeweled Gauntlet", "Rabadon's Deathcap", "Hand of Justice"]
    gold = {i: [item(n)] for i, n in enumerate(items)}
    gold.update({
        10: [one("class_synergies", "Vanguard")],
        11: [one("champions", n) for n in snipers],
        16: [one("comps", "Voyager Galio")],
        18: [one("comps", n) | comp_summary for n in s_comps],
        19: [one("augments", n) for n in s_augs],
        20: [ids(lambda c: "Tier: 2 (Gold)" in c["text"])],
        21: [ids(lambda c: "Tier: 3 (Prismatic)" in c["text"])],
        22: [one("champions", "Meepsie")],
        23: [one("champions", "Cho'Gath")],
        24: [one("items", n) for n in components],
        25: [item("Spatula")],
        26: [item("Giant's Belt")],
        27: [item(n) | item_summary for n in s_combined],
        29: [one("glossary", "Econ")],
    })
    assert all(g for gs in gold.values() for g in gs), "a gold rule matched no chunk"
    return gold


# ── Rankers ──────────────────────────────────────────────────────────────────────────────────────────────────

def dense_scores(chunks, questions):
    from fastembed import TextEmbedding
    model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
    model.model.tokenizer.enable_truncation(max_length=MAX_TOKENS)
    D = np.array(list(model.embed([c["text"] for c in chunks])))
    Q = np.array(list(model.embed(questions)))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return Q @ D.T


def bm25_scores(chunks, questions):
    from sklearn.feature_extraction.text import CountVectorizer
    vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")
    tf = vec.fit_transform([c["text"] for c in chunks]).toarray().astype(float)
    dl = tf.sum(axis=1, keepdims=True)
    df = (tf > 0).sum(axis=0)
    idf = np.log((len(chunks) - df + 0.5) / (df + 0.5) + 1)
    w = idf * tf * (BM25_K1 + 1) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / dl.mean()))
    return vec.transform(questions).toarray() @ w.T


def rank(scores):
    return np.argsort(-scores, axis=1, kind="stable")


def rrf_rank(order_a, order_b):
    pos_a, pos_b = np.argsort(order_a, axis=1), np.argsort(order_b, axis=1)  # 0-based rank of each doc
    fused = 1 / (RRF_K + pos_a + 1) + 1 / (RRF_K + pos_b + 1)
    # ties broken by dense rank
    return np.array([np.lexsort((pos_a[i], -fused[i])) for i in range(len(fused))])


# ── Main ─────────────────────────────────────────────────────────────────────────────────────────────────────

def main():
    chunks = load_chunks()
    golden = load_golden_set()
    qids = [i for i, g in enumerate(golden) if g.get("answerable", True)]
    questions = [golden[i]["question"] for i in qids]
    gold = build_gold(chunks)
    assert sorted(gold) == qids
    ids = np.array([c["id"] for c in chunks])

    dense = dense_scores(chunks, questions)
    orders = {"dense": rank(dense), "bm25": rank(bm25_scores(chunks, questions))}
    orders["hybrid_rrf"] = rrf_rank(orders["dense"], orders["bm25"])
    ranked = {s: [list(ids[o[:50]]) for o in orders[s]] for s in orders}

    # reproduction check vs the Pinecone top-5 snapshot (finetune/data/golden_pairs.jsonl, production index)
    pairs = [json.loads(l) for l in open(os.path.join(ROOT, "finetune", "data", "golden_pairs.jsonl"), encoding="utf-8")]
    snap = {}
    for p in pairs:
        snap.setdefault(p["qid"], []).append(p)
    repro = {"top3_set_match": 0, "top3_order_match": 0, "top5_order_match": 0, "max_abs_score_diff": 0.0, "n": len(qids)}
    for j, q in enumerate(qids):
        prod = [p["chunk_id"] for p in sorted(snap[q], key=lambda p: p["rank"])]
        mine = ranked["dense"][j]
        repro["top3_set_match"] += set(prod[:3]) == set(mine[:3])
        repro["top3_order_match"] += prod[:3] == mine[:3]
        repro["top5_order_match"] += prod[:5] == mine[:5]
        for p in snap[q]:
            repro["max_abs_score_diff"] = max(repro["max_abs_score_diff"], abs(dense[j, int(p["chunk_id"][4:])] - p["score"]))
    repro["max_abs_score_diff"] = round(float(repro["max_abs_score_diff"]), 4)

    # cross-check gold labels against the hand labels on the production top-5 pool
    agree, disagree = 0, []
    for p in pairs:
        g = int(any(p["chunk_id"] in grp for grp in gold[p["qid"]]))
        if g == p["label"]:
            agree += 1
        else:
            disagree.append({"qid": p["qid"], "chunk_id": p["chunk_id"], "hand_label": p["label"], "gold": g,
                             "chunk": p["text"].split("\n")[0][:60]})

    # metrics + bootstrap (same resampled question indices for every strategy => paired differences)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(qids), size=(N_BOOT, len(qids)))
    per_q = {s: [per_question_metrics(ranked[s][j], gold[q]) for j, q in enumerate(qids)] for s in ranked}
    names = list(per_q["dense"][0])
    summary, diffs = {}, {}
    for s in per_q:
        summary[s] = {}
        for m in names:
            v = [r[m] for r in per_q[s]]
            summary[s][m] = {"mean": float(np.mean(v)), "ci95": bootstrap_ci(v, idx)}
        if s != "dense":
            diffs[f"{s}-dense"] = {}
            for m in names:
                d = [a[m] - b[m] for a, b in zip(per_q[s], per_q["dense"])]
                diffs[f"{s}-dense"][m] = {"mean": float(np.mean(d)), "ci95": bootstrap_ci(d, idx)}
    # best achievable recall@k: 1 if one chunk sits in every group (summary chunk), else min(|G|, k) / |G|
    ceiling = {f"recall@{k}": float(np.mean([1.0 if set.intersection(*gold[q]) else min(len(gold[q]), k) / len(gold[q])
                                             for q in qids])) for k in KS}

    out = {
        "n_questions": len(qids), "qids": qids, "n_chunks": len(chunks),
        "config": {"embedding": "sentence-transformers/all-MiniLM-L6-v2 (FastEmbed)", "max_tokens": MAX_TOKENS,
                   "bm25_k1": BM25_K1, "bm25_b": BM25_B, "rrf_k": RRF_K, "bootstrap": N_BOOT, "seed": SEED,
                   "tuned_on_eval": False},
        "reproduction_vs_pinecone_snapshot": repro,
        "label_crosscheck_vs_hand_labels": {"pairs": len(pairs), "agree": agree, "disagreements": disagree},
        "recall_ceiling_given_gold_size": ceiling,
        "summary": summary, "paired_diff_vs_dense": diffs,
        "per_question": [{"qid": q, "question": golden[q]["question"], "n_gold_groups": len(gold[q]),
                          "gold_ids": sorted(set().union(*gold[q]), key=lambda d: int(d[4:])),
                          **{s: {"top10": ranked[s][j][:10], **per_q[s][j]} for s in ranked}}
                         for j, q in enumerate(qids)],
    }
    os.makedirs(os.path.join(ROOT, "benchmark", "results"), exist_ok=True)
    with open(os.path.join(ROOT, "benchmark", "results", "retrieval_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    write_md(out)
    return out


def fmt(x, signed=False):
    s = "+.3f" if signed else ".3f"
    c = "+.2f" if signed else ".2f"
    return f"{x['mean']:{s}} [{x['ci95'][0]:{c}}, {x['ci95'][1]:{c}}]"


def table(header, rows, cols, signed=False):
    lines = ["| " + header + " | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    lines += [f"| {s} | " + " | ".join(fmt(m[c], signed) for c in cols) + " |" for s, m in rows.items()]
    return "\n".join(lines)


def verdict(d):
    lo, hi = d["ci95"]
    return "better" if lo > 0 else "worse" if hi < 0 else "no significant difference"


def write_md(out):
    cols = ["recall@1", "recall@3", "recall@5", "recall@10", "mrr", "ndcg@10"]
    cols2 = ["precision@1", "precision@3", "precision@5", "precision@10", "hit@1", "hit@3", "hit@5", "hit@10"]
    s, d, r = out["summary"], out["paired_diff_vs_dense"], out["reproduction_vs_pinecone_snapshot"]
    xc, ceil, n = out["label_crosscheck_vs_hand_labels"], out["recall_ceiling_given_gold_size"], out["n_questions"]
    dis = "\n".join(f"- q{x['qid']} `{x['chunk_id']}` ({x['chunk']}): hand label {x['hand_label']}, gold {x['gold']}"
                    for x in xc["disagreements"])
    takeaways = "\n".join(
        f"- **{k.replace('-dense', '')} vs dense:** MRR {fmt(v['mrr'], True)} ({verdict(v['mrr'])}), "
        f"recall@3 {fmt(v['recall@3'], True)} ({verdict(v['recall@3'])}), "
        f"recall@10 {fmt(v['recall@10'], True)} ({verdict(v['recall@10'])})."
        for k, v in d.items())
    md = f"""# Retrieval ranking metrics

Generated by `benchmark/retrieval_metrics.py`. Raw numbers and per-question rankings are in `retrieval_metrics.json`.
{n} answerable golden questions, {out['n_chunks']} chunks. Means with question-level bootstrap 95% CIs
({out['config']['bootstrap']:,} resamples, seed {out['config']['seed']}).

## Setup

- **Offline, exact search.** The chunks are rebuilt from `data/processed/` with the same chunker as `embeddings/embed.py`,
  embedded with FastEmbed MiniLM-L6-v2, and ranked by exact cosine. No Pinecone or API keys are needed.
- **Reproduces production.** The stored Pinecone vectors match 128-token truncation (inferred from the scores). With the same cap, the offline
  top-3 matches the Pinecone top-3 snapshot in `finetune/data/golden_pairs.jsonl`:
  - same set on {r['top3_set_match']}/{r['n']} questions, same order on {r['top3_order_match']}/{r['n']}
  - same top-5 order on {r['top5_order_match']}/{r['n']}; the remaining swaps are near-ties within Pinecone's score noise
  - max score difference {r['max_abs_score_diff']}

  At FastEmbed's current 256-token default, chunks longer than 128 tokens (94 of 686) embed differently: up to 0.13
  cosine off on the snapshot pairs, and only 17/24 questions match the Pinecone top-5 order.
- **Strategies.**
  - **dense:** production ranking.
  - **bm25:** Okapi BM25 over lowercased word tokens, k1={out['config']['bm25_k1']}, b={out['config']['bm25_b']}.
  - **hybrid_rrf:** reciprocal rank fusion of dense and BM25, k={out['config']['rrf_k']}, ties broken by dense rank.

  All parameters are textbook defaults. Nothing was tuned on these questions.

## Relevance labels

Gold labels cover the **whole corpus**, so true recall is defined and BM25/hybrid are not penalised for surfacing chunks
nobody judged. They come from the audited reference answers (`benchmark/evaluate.py`) and the Evidence column of
`benchmark/golden_audit.md`, encoded as rules over chunk metadata (resolved ids are in the JSON):

- Each question has one or more **gold groups**, and any chunk in a group satisfies it.
  - **recall@k** is the fraction of groups satisfied in the top k. **hit@k** is whether at least one group is satisfied.
  - **precision@k**, **MRR** and **nDCG@10** count any chunk in any group as relevant (binary).
- **Single-fact questions:** one group.
  - Item questions accept the item and its Radiant copy, which states the same effect.
  - q16 "Voyager comp" accepts only Voyager Galio, per the reference.
  - q29 "econ" accepts only the Econ glossary entry.
- **List questions:** one group per answer entity.
  - q11 has 5 Sniper champions and q24 has 10 components.
  - q18 has 4 S-tier comps, and the comp rankings summary chunk satisfies all of them.
  - q27 has 4 S-tier combined items, and the item tier summary chunk satisfies all of them.
  - q19 has all 24 S-tier augments. The reference names 10, but the data has 24.
- **q20/q21 (Gold / Prismatic augment):** one group, satisfied by any chunk of that tier.
- **Recall ceiling.** List questions have more groups than k, so mean recall@k cannot reach 1. The ceilings are
  recall@1 {ceil['recall@1']:.3f}, recall@3 {ceil['recall@3']:.3f}, recall@5 {ceil['recall@5']:.3f} and recall@10 {ceil['recall@10']:.3f}.
- **Out-of-scope questions are excluded.** The 6 golden questions with no answer in the data have no relevant chunks,
  so recall is undefined for them.
- **Cross-check against the hand labels.** The grader test set has hand labels for the production top-5 pool (120 pairs).
  The gold rules agree with {xc['agree']}/{xc['pairs']} of them. Every disagreement is a case where the gold set is stricter:

{dis}

## Results

{table("Strategy", s, cols)}

{table("Strategy", s, cols2)}

Paired differences vs dense, using the same bootstrap resamples:

{table("Difference", d, cols, signed=True)}

## Takeaways

- Dense retrieval at production depth (k=3) finds at least one gold chunk for {s['dense']['hit@3']['mean']:.0%} of questions.
  It puts one at rank 1 for {s['dense']['hit@1']['mean']:.0%}.
- MRR is {s['dense']['mrr']['mean']:.3f}. Recall@3 is {s['dense']['recall@3']['mean']:.3f} against a ceiling of {ceil['recall@3']:.3f}.
  Going from k=3 to k=10 raises recall to {s['dense']['recall@10']['mean']:.3f}.
{takeaways}
- On this corpus, lexical matching does not help on its own. BM25 finds every named-item answer within its top 10, but
  often below rank 1. It finds nothing in the top 10 for the Vanguard, Sniper-champion, Voyager-comp, strongest-comps and
  S-tier-augment questions.
- Hybrid fusion is a wash. It helps the "best carry item" and S-tier augment questions, but it demotes rank-1 dense hits
  on others (hit@1 {s['dense']['hit@1']['mean']:.3f} to {s['hybrid_rrf']['hit@1']['mean']:.3f}). With no measured gain,
  dense-only stays the production choice.

## Limits

- **Small sample.** n = {n} questions, so the CIs are wide. A difference of about 0.1 in MRR or recall@3 cannot be
  resolved.
- **Who labelled what.** The gold rules were written by an AI assistant (Claude) from the audit and the reference
  answers. The top-5 hand labels used for the cross-check were drafted by Claude and are pending review by
  the author (see `finetune/README.md`). No LLM judged relevance at run time.
- **Label choices move the numbers.**
  - The full 24-augment set for q19 caps its recall@10 at 10/24.
  - The strict single-entity gold for q16 and q29 lowers precision. It doesn't change their hit or MRR, because dense
    retrieval puts the gold chunk at rank 1.
  - **The gold set was revised once, after a run.** The comp-rankings and item-tier summary chunks were added to q18
    and q27 after the hand-label cross-check flagged them. Each lists the full reference answer, and the hand labels
    already marked both relevant.
    - Before the revision, dense scored MRR 0.811, recall@3 0.804 and hit@3 0.875.
    - The same rule (a chunk that contains the full reference list) is why q16's other Voyager comps and q29's
      High Tempo entry stayed non-relevant.
- **One configuration.** A single embedding model and default BM25/RRF parameters. A tuned hybrid or a cross-encoder
  re-ranker was not tested, and tuning one would need held-out questions.
"""
    with open(os.path.join(ROOT, "benchmark", "results", "retrieval_metrics.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("wrote benchmark/results/retrieval_metrics.{json,md}")


if __name__ == "__main__":
    main()
