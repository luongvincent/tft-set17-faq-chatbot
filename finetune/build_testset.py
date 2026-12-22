"""
Build the grader test set: top-5 Pinecone chunks for each answerable golden question.
Labels are added by hand afterwards (label rule in finetune/README.md), never by a model.

Run from chatbot/ with the bot venv:  tft-faq-bot/venv/Scripts/python finetune/build_testset.py
Output: finetune/data/golden_pairs.jsonl
"""

import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv(".env")

from retrieval.retrieve import _embed, get_index

TOP_K = 5
OUT = os.path.join("finetune", "data", "golden_pairs.jsonl")

spec = importlib.util.spec_from_file_location("ev", os.path.join("benchmark", "evaluate.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

if __name__ == "__main__":
    index = get_index()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        for qid, g in enumerate(ev.GOLDEN_SET):
            if not g.get("answerable", True):
                continue
            res = index.query(vector=_embed(g["question"]), top_k=TOP_K, include_metadata=True)
            for rank, m in enumerate(res.matches):
                f.write(json.dumps({"qid": qid, "question": g["question"], "chunk_id": m.id, "rank": rank,
                                    "score": round(m.score, 4), "text": m.metadata["text"], "label": None},
                                   ensure_ascii=False) + "\n")
    print("wrote", OUT)
