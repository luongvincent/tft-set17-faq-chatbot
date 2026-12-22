# TFT Set 17 FAQ Chatbot

A full-stack RAG chatbot for Teamfight Tactics Set 17. Ask questions in plain English about champions, items, augments, traits, meta comps, and patch notes.

**Live demo:** [tft-set17-faq-chatbot.vercel.app](https://tft-set17-faq-chatbot.vercel.app/)

---

## Architecture

![Architecture](architecture.png)

---

## How It Works

### Ingest (offline, re-runs per patch)

Playwright and BeautifulSoup scrapers pull raw game data from 4+ sources. Parsers convert it to structured `.txt` chunks saved in `data/processed/`, which are then embedded with FastEmbed (MiniLM-L6-v2, 384-dim, ONNX) and upserted into Pinecone.

### Query (live)

1. Request hits FastAPI on Render — input is validated with Pydantic
2. Normalised prompt checked against a 500-slot in-memory LRU cache (`X-Cache: HIT` returned immediately if found)
3. On a cache miss the CRAG pipeline runs:
   - **Retrieve** — embed query, pull top-3 chunks from Pinecone by cosine similarity
   - **Grade documents** — gpt-oss-20B scores each chunk as relevant or not
   - **Route** — if relevant chunks found, go to generate; otherwise rewrite the query and retry (bounded retries), or fall back to a no-context response
   - **Generate** — gpt-oss-120B produces a grounded answer from the relevant chunks
   - **Grade answer** — gpt-oss-20B checks for hallucinations; if found and retries remain, rewrites and re-retrieves
4. Answer cached and returned to the static frontend on Vercel

---

## Tech Stack

| Layer | Technology | Detail |
| --- | --- | --- |
| LLM — generation | Groq · gpt-oss-120B | Grounded answer synthesis (Llama 3.3 70B until Groq retired it) |
| LLM — grader | Groq · gpt-oss-20B | Doc relevance · rewrite · hallucination grading |
| Fine-tuned grader (offline) | Qwen3-0.6B + LoRA (PEFT) | Drop-in relevance grader, see [Fine-tuned grader](#3-fine-tuned-relevance-grader) |
| Orchestration | LangGraph + LangChain | CRAG state machine · bounded retries |
| Vector store | Pinecone (serverless) | 686 chunks · top-3 cosine similarity |
| Embeddings | FastEmbed · MiniLM-L6-v2 | 384-dim · ONNX · in-process on Render |
| Response cache | In-memory LRU (500 slots) | Keyed on normalised prompt · `X-Cache` header |
| Backend | FastAPI + Uvicorn on Render | REST API · Pydantic validation · CORS |
| Frontend | HTML · CSS · JS (static SPA) | Deployed to Vercel edge CDN |
| Scraping | Playwright + BeautifulSoup · JSON APIs | op.gg / Mobalytics pages · MetaTFT / TFT Academy APIs |

---

## Evaluation

All numbers below come from `benchmark/ablate.py` (results in `benchmark/results/report.md`). Generator gpt-oss-120B,
grader gpt-oss-20B, RAGAS judge Qwen3.8-27B (a different model family, so the judge isn't grading its own outputs).
Differences are paired bootstrap 95% CIs over questions.

### 1. The eval set had to be fixed first

An audit of the original 30-question golden set against the knowledge base found only **7/30 reference answers matched
the data**: 10 contradicted it and 4 asked about traits that don't exist in Set 17
([`benchmark/golden_audit.md`](benchmark/golden_audit.md)). The references were rewritten from `data/processed/` only.
24 answerable questions are scored with RAGAS; 6 out-of-scope questions are scored on whether the bot refuses instead of
inventing an answer. (Earlier published scores of 0.89 / 0.78 / 0.60 were measured against the flawed references and
are withdrawn.)

### 2. RAG vs CRAG (k = 3, 24 answerable questions)

| Pipeline | Faithfulness | Context Precision | Context Recall | Out-of-scope refusals |
| --- | --- | --- | --- | --- |
| Plain RAG | **0.911** | 0.733 | 0.750 | 4/6 |
| CRAG, gpt-oss-20B grader | 0.787 | 0.649 | 0.625 | 5/6 |
| CRAG, fine-tuned Qwen3-0.6B grader | 0.741 | 0.712 | 0.667 | **6/6** |

- Plain RAG gives the most faithful answers (CRAG −0.124, CI [−0.22, −0.04]). Most of the gap comes from a few
  questions where the grader rejected every retrieved chunk.
- CRAG gives **no measurable abstention benefit** either. On a separate 30-question out-of-scope set
  (`benchmark/abstention_eval.py`, entities grep-verified absent from the data, graded by hand), CRAG refused correctly on
  27/30 and plain RAG on 26/30. The two disagree on only 3 questions (exact McNemar p = 1.0). The 6-question column above
  is the golden subset of that set and is too small to separate them.
- Net result: on this knowledge base, CRAG's extra LLM calls don't pay for themselves; plain RAG is more faithful and refuses
  about as well. Worst failure in both: asked about patch 17.2, both presented the 17.1 notes as 17.2.

### 3. Fine-tuned relevance grader

CRAG's per-chunk relevance call was distilled from gpt-oss-20B into **Qwen3-0.6B with LoRA** (PEFT, rank 16), trained on a
6 GB GTX 1060 using 1,440 (question, chunk) pairs labelled by gpt-oss-120B. Test set: 120 hand-labelled pairs from the golden
questions, never used for training or threshold tuning. Details in [`finetune/README.md`](finetune/README.md).

| Grader (top-3 pairs) | Precision | Recall | F1 |
| --- | --- | --- | --- |
| gpt-oss-20B | 0.829 | 0.919 | 0.872 |
| Qwen3-0.6B LoRA v1 | 0.955 | 0.568 | 0.712 |
| Qwen3-0.6B LoRA v2 | 0.917 | 0.892 | 0.904 |

- v1 over-rejected chunks that are one example of a broader category ("What does a Gold augment do?"). Adding 96
  category-style training questions raised recall from 0.57 to 0.89. This fix was chosen after inspecting v1's test errors.
- v2 **matches** the 20B grader both on its own (F1 +0.032, CI [−0.10, +0.16]) and end-to-end in CRAG (no significant
  difference on any RAGAS metric), at about 1/30th the size, locally and deterministically.
- Caveats: single seed, 24 questions, Groq generation is not fully deterministic. The live demo still uses the Groq grader,
  because Render's free tier can't host the local model.

---

## Knowledge Base

686 chunks across 6 categories scraped from 4+ sources.

| Category | What was collected | Source | Method |
| --- | --- | --- | --- |
| **Champions** | Name, cost, traits, ability descriptions, recommended items | op.gg | Playwright + BeautifulSoup |
| **Items** | Component + combined items, stats, S/A/B/C tier ratings | Mobalytics · TFT Academy | Playwright + BeautifulSoup · JSON API |
| **Augments** | Silver, gold, prismatic augments with descriptions and tier ratings | Mobalytics · TFT Academy | Playwright + BeautifulSoup · JSON API |
| **Traits** | Origin and class synergies with breakpoint effects | op.gg | Playwright + BeautifulSoup |
| **Meta Comps** | Top compositions, unit lists, trait activations, item builds, placement stats | MetaTFT | JSON API |
| **Patch Notes** | Set 17 patch changes, buff/nerf summaries | op.gg | BeautifulSoup |

op.gg and Mobalytics pages are rendered with **Playwright** and parsed with **BeautifulSoup**; MetaTFT and TFT Academy expose **JSON APIs** that are fetched directly. Parsers then clean the raw text: they drop UI/filter text, rebuild fragmented names against known trait/item lists, normalise game IDs to display names, join tier ratings across sources by normalised name, and drop comps with fewer than 1,000 games sampled.

## Retrieval ranking metrics

Offline re-ranking of the 24 answerable golden questions over all 686 chunks (`benchmark/retrieval_metrics.py`). It matches a saved production Pinecone top-3 snapshot on 24/24 questions. Dense retrieval: MRR 0.858 [0.74, 0.97], recall@3 0.846 [0.70, 0.97], hit@3 0.917. BM25 is significantly worse (MRR -0.337 [-0.50, -0.17]), and BM25+dense reciprocal rank fusion shows no significant gain (MRR -0.067 [-0.20, +0.06]). Gold labels, method and limits are in [`benchmark/results/retrieval_metrics.md`](benchmark/results/retrieval_metrics.md).
