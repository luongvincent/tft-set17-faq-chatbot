"""
Run the production gpt-oss-20b relevance grader (retrieval.graph.grade_doc_llm) over the golden test pairs.
Resumable. Run from chatbot/ with the bot venv:  tft-faq-bot/venv/Scripts/python finetune/grade_groq.py
Output: finetune/results/pred_gptoss20b.jsonl  ({"i": pair index, "pred": 0|1})
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv(".env")

from retrieval.graph import grade_doc_llm

PAIRS = os.path.join("finetune", "data", "golden_pairs.jsonl")
OUT = os.path.join("finetune", "results", "pred_gptoss20b.jsonl")

if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(l)["i"] for l in open(OUT, encoding="utf-8")}
    rows = [json.loads(l) for l in open(PAIRS, encoding="utf-8")]
    with open(OUT, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            if i in done:
                continue
            pred = int(grade_doc_llm(r["question"], r["text"]))
            f.write(json.dumps({"i": i, "pred": pred}) + "\n")
            f.flush()
            print(f"  {i} q{r['qid']} r{r['rank']} label={r['label']} pred={pred}", flush=True)
