"""
Build grader training data. Resumable stages, run from chatbot/ with the bot venv:

  tft-faq-bot/venv/Scripts/python finetune/make_data.py gen       # 120b writes 1 question per source chunk
  tft-faq-bot/venv/Scripts/python finetune/make_data.py label     # top-5 retrieval + 120b relevance labels

Leakage guards: chunks labelled relevant in the golden test set are never question sources, and
questions too close to a golden question (cosine >= 0.85) are dropped. Train/val split is by source chunk.
Labels come from gpt-oss-120b (not the 20b grader being replaced, not the RAGAS judge).
"""

import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dotenv import load_dotenv

load_dotenv(".env")

from groq import Groq, RateLimitError

from retrieval.retrieve import _embed, get_index

DATA = os.path.join("finetune", "data")
QUESTIONS = os.path.join(DATA, "questions.jsonl")
TRAIN = os.path.join(DATA, "train_pairs.jsonl")
TEACHER = "openai/gpt-oss-120b"
N_SOURCES = 240
N_BROAD = 100
BATCH = 8
TOP_K = 5
VAL_FRACTION = 0.15

RULE = """Label 1 if the document contains information that helps answer the question; partially relevant counts. Otherwise 0.
Conventions: a Radiant version of the item asked about counts (it states the same effect). A document that only GIVES the item/champion asked about (e.g. an augment "Gain a X") without describing it does not count. A trait/emblem chunk that names a trait without describing what was asked does not count. Chunks that list or rank the entities asked about count."""

client = Groq(max_retries=10)


def _chat(prompt: str) -> dict:
    while True:
        try:
            r = client.chat.completions.create(
                model=TEACHER, temperature=0, reasoning_effort="low",
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
            )
            return json.loads(r.choices[0].message.content)
        except RateLimitError as e:
            if "per day" in str(e).lower() or "(tpd)" in str(e).lower() or "(rpd)" in str(e).lower():
                print("STOPPED: daily quota hit, re-run later.\n", str(e)[:200])
                sys.exit(2)
            time.sleep(20)


def _read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def _append(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _all_chunks(index):
    ids = [i for page in index.list() for i in page]
    chunks = {}
    for k in range(0, len(ids), 100):
        for vid, v in index.fetch(ids=ids[k:k + 100]).vectors.items():
            chunks[vid] = v.metadata
    return chunks


STYLE_MIXED = ("Vary the style: about half direct ('What does X do?', 'What tier is X?'), the rest broader questions "
               "this document is one piece of the answer to ('Which champions have trait Y?', 'What are good items for "
               "attack speed carries?', 'Which augments give gold?').")
# Round 2: the v1 grader over-rejected chunks that are one example of a broader category (see README).
STYLE_BROAD = ("Write a BROAD question about a category, tier, trait, comp family or list that this document is only ONE "
               "example or piece of the answer to; do NOT name this document's own item/champion/augment. Examples: "
               "'Which augments are Silver tier?', 'What comps use the Dark Star trait?', 'Which champions cost 4 gold?', "
               "'What do Radiant items do?', 'What is an Artifact item?'.")


def stage_gen(broad=False):
    index = get_index()
    golden = _read(os.path.join(DATA, "golden_pairs.jsonl"))
    blocked = {r["chunk_id"] for r in golden if r["label"] == 1}
    chunks = _all_chunks(index)
    # Header-only file intros carry little content; skip them as question sources.
    pool = sorted(cid for cid, m in chunks.items() if cid not in blocked and not m["text"].lstrip().startswith("# "))
    rng = random.Random(0)
    done = {q["source_id"] for q in _read(QUESTIONS)}
    if broad:  # fresh sources only, never ones round 1 already used
        n_left = N_BROAD - sum(q.get("kind") == "broad" for q in _read(QUESTIONS))
        todo = random.Random(1).sample([c for c in pool if c not in done], max(0, n_left))
    else:
        todo = [s for s in rng.sample(pool, min(N_SOURCES, len(pool))) if s not in done]
    print(f"{len(chunks)} chunks, {len(blocked)} blocked (golden evidence), {len(todo)} sources to go")
    for b in range(0, len(todo), BATCH):
        batch = todo[b:b + BATCH]
        docs = "\n\n".join(f"[{j}] {chunks[c]['text'][:900]}" for j, c in enumerate(batch))
        out = _chat(
            "You write questions a Teamfight Tactics Set 17 player might ask a FAQ chatbot.\n"
            "For EACH numbered document below, write one natural question that the document helps answer. "
            + (STYLE_BROAD if broad else STYLE_MIXED) + " Don't copy exact numbers into the question.\n"
            'Return JSON: {"questions": [{"doc": 0, "question": "..."}, ...]}\n\n' + docs
        )
        for item in out.get("questions", []):
            j = item.get("doc")
            if isinstance(j, int) and 0 <= j < len(batch) and item.get("question"):
                _append(QUESTIONS, {"source_id": batch[j], "question": item["question"].strip(),
                                    "kind": "broad" if broad else "mixed"})
        print(f"  gen {min(b + BATCH, len(todo))}/{len(todo)}", flush=True)


def stage_label():
    index = get_index()
    import importlib.util
    spec = importlib.util.spec_from_file_location("ev", os.path.join("benchmark", "evaluate.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    gold = np.array([_embed(g["question"]) for g in ev.GOLDEN_SET])
    gold /= np.linalg.norm(gold, axis=1, keepdims=True)

    done = {r["question"] for r in _read(TRAIN)}
    for q in _read(QUESTIONS):
        if q["question"] in done:
            continue
        v = np.array(_embed(q["question"]))
        sim = float((gold @ (v / np.linalg.norm(v))).max())
        if sim >= 0.85:
            print(f"  skip (too close to golden, {sim:.2f}): {q['question']}")
            done.add(q["question"])
            continue
        res = index.query(vector=v.tolist(), top_k=TOP_K, include_metadata=True)
        docs = "\n\n".join(f"[{j}] {m.metadata['text'][:900]}" for j, m in enumerate(res.matches))
        out = _chat(
            f"{RULE}\n\nQuestion: {q['question']}\n\nDocuments:\n{docs}\n\n"
            'Return JSON: {"labels": [0 or 1 for each document, in order]}'
        )
        labels = out.get("labels", [])
        if len(labels) != len(res.matches) or any(l not in (0, 1) for l in labels):
            print(f"  bad label output, skipped: {q['question']}")
            continue
        # Split by source chunk so val questions never share a source with train questions.
        split = "val" if int(hashlib.md5(q["source_id"].encode()).hexdigest(), 16) % 100 < VAL_FRACTION * 100 else "train"
        for rank, (m, lab) in enumerate(zip(res.matches, labels)):
            _append(TRAIN, {"question": q["question"], "source_id": q["source_id"], "chunk_id": m.id, "rank": rank,
                            "score": round(m.score, 4), "text": m.metadata["text"], "label": int(lab), "split": split})
        done.add(q["question"])
        print(f"  label {len(done)} {split} {labels} :: {q['question'][:70]}", flush=True)


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    stages = {"gen": stage_gen, "broad": lambda: stage_gen(broad=True), "label": stage_label}
    stages.get(stage, lambda: sys.exit("usage: make_data.py gen|broad|label"))()
