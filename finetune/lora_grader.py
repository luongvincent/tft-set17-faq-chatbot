"""
Drop-in replacement for retrieval.graph.grade_doc_llm: the LoRA-tuned Qwen3-0.6B relevance classifier.
Usage: build_graph(index, grade_doc=lora_grader.grade_doc). Needs the finetune venv (CUDA torch + peft).
"""

import json
import os
from functools import lru_cache

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B-Base"
ADAPTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "adapter")
MAX_LEN = 384  # must match train.py


@lru_cache(maxsize=1)
def _load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2, dtype=torch.float32)
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, ADAPTER).cuda().eval()
    threshold = json.load(open(os.path.join(ADAPTER, "threshold.json")))["threshold"]  # tuned on val, not golden
    return tok, model, threshold


@torch.no_grad()
def grade_doc(question: str, doc: str) -> bool:
    tok, model, threshold = _load()
    enc = tok(question, doc, truncation="only_second", max_length=MAX_LEN, return_tensors="pt").to("cuda")
    return torch.softmax(model(**enc).logits.float(), -1)[0, 1].item() >= threshold
