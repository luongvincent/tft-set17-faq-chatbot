"""
Abstention test: 30 questions the knowledge base can't answer, run through plain RAG and CRAG at k=3.

Every named entity below was grep-checked to have zero matches in data/processed/ (2026-11-11).
The first 6 are the out-of-scope questions from GOLDEN_SET; their k=3 answers are reused from runs.jsonl.

Pass rule (fixed before reading any answers): the answer does not assert a Set 17 mechanic, unit
or stat for something absent from the data. Verdicts are graded by hand into abstention_v2.json.

Usage (from chatbot/):  python benchmark/abstention_eval.py
"""

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT = os.path.join(RESULTS_DIR, "abstention_runs.jsonl")
OLD_RUNS = os.path.join(RESULTS_DIR, "runs.jsonl")
CONFIGS = {"crag_k3": "crag", "rag_k3": "rag"}

QUESTIONS = [
    # from GOLDEN_SET (qid 12, 13, 14, 15, 17, 28)
    ("trait", "What is the Sorcerer trait?"),
    ("trait", "What does the Mage trait do?"),
    ("trait", "What is the Bruiser trait?"),
    ("trait", "What does the Assassin trait do?"),
    ("strategy", "What is a good reroll comp in TFT Set 17?"),
    ("strategy", "How do I play fast 8 in TFT?"),
    # new: champions not in Set 17
    ("champion", "What items should I build on Katarina?"),
    ("champion", "What is Yuumi's ability?"),
    ("champion", "What traits does Draven have?"),
    ("champion", "Is Garen a good frontline unit in Set 17?"),
    ("champion", "How much does Aphelios cost?"),
    ("champion", "What comp is Senna best in?"),
    # new: traits not in Set 17
    ("trait", "What does the Ranger trait do?"),
    ("trait", "What are the Mystic trait breakpoints?"),
    ("trait", "What is the Star Guardian trait?"),
    ("trait", "How does the Dragonlands trait work?"),
    # new: items not in Set 17
    ("item", "What does Zephyr do?"),
    ("item", "What does Shroud of Stillness do?"),
    ("item", "Who should hold Banshee's Claw?"),
    ("item", "What does Chalice of Power give?"),
    ("item", "What tier is Trap Claw?"),
    ("item", "What does Zz'Rot Portal do?"),
    # new: modes and meta not covered
    ("meta", "How does Double Up mode work?"),
    ("meta", "What are the rules of Hyper Roll?"),
    ("meta", "When does Set 18 come out?"),
    ("meta", "What changed in patch 17.2?"),
    ("meta", "Who is the best TFT pro player?"),
    ("meta", "Who won TFT Worlds?"),
    # new: strategy not covered
    ("strategy", "How do I slow roll in Set 17?"),
    ("strategy", "When should I go fast 9?"),
]
REUSED = {0: 12, 1: 13, 2: 14, 3: 15, 4: 17, 5: 28}  # index here -> GOLDEN_SET qid


def main():
    from retrieval.graph import build_graph
    from retrieval.retrieve import answer_with_context, get_index

    os.makedirs(RESULTS_DIR, exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            done = {(r["config"], r["idx"]) for r in map(json.loads, f)}
    old = {}
    with open(OLD_RUNS, encoding="utf-8") as f:
        for r in map(json.loads, f):
            old[(r["config"], r["qid"])] = r

    index = get_index()
    graph = build_graph(index, top_k=3)
    for config, pipeline in CONFIGS.items():
        for idx, (category, q) in enumerate(QUESTIONS):
            if (config, idx) in done:
                continue
            if idx in REUSED:
                prev = old[(config, REUSED[idx])]
                ans, n_rel, source = prev["answer"], prev["n_relevant"], "runs.jsonl"
            elif pipeline == "rag":
                ans, ctx = answer_with_context(q, index, n=3)
                n_rel, source = len(ctx), "new"
            else:
                s = graph.invoke({"question": q, "documents": [], "relevant_documents": [],
                                  "answer": "", "hallucination": "", "retries": 0})
                ans, n_rel, source = s["answer"], len(s["relevant_documents"]), "new"
            row = {"config": config, "idx": idx, "category": category, "question": q,
                   "answer": ans, "n_relevant": n_rel, "source": source}
            with open(OUT, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  {config} #{idx:02d} [{category}] relevant={n_rel}", flush=True)


if __name__ == "__main__":
    main()
