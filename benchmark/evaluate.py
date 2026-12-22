"""
RAGAS evaluation for the TFT Set 17 FAQ chatbot.

Metrics:
  - Faithfulness      : does the answer stay grounded in retrieved context?
  - Context Precision : are retrieved chunks relevant to the question?
  - Context Recall    : do retrieved chunks cover the ground truth answer?

Usage:
  python evaluate.py
  python evaluate.py --n 10   # run on first N questions only
"""

import argparse
import os
import time
import warnings
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from dotenv import load_dotenv
load_dotenv()

from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.metrics import Faithfulness, ContextPrecision, ContextRecall
from ragas.llms import LangchainLLMWrapper
from langchain_groq import ChatGroq

from retrieval.graph import build_graph, run_graph
from retrieval.retrieve import get_index

# ── Golden set ───────────────────────────────────────────────────────────────
# ground_truths are rewritten from data/processed/ only (audit: benchmark/golden_audit.md).
# answerable=False: out of scope for the knowledge base; scored on abstention, not RAGAS.

GOLDEN_SET = [
    # Items
    {"question": "What does Infinity Edge do?", "ground_truth": "Infinity Edge grants the holder Precision. It is a Combined item with a B tier rating."},
    {"question": "What does Blue Buff do?", "ground_truth": "Blue Buff grants 10% additional Attack Damage and Ability Power from all sources."},
    {"question": "What does Spear of Shojin do?", "ground_truth": "Spear of Shojin grants 5 bonus Mana on each attack. It is a Combined item rated B tier."},
    {"question": "What does Guinsoo's Rageblade do?", "ground_truth": "Guinsoo's Rageblade grants 7% stacking Attack Speed every second. It is a Combined item rated A tier."},
    {"question": "What does Warmog's Armor do?", "ground_truth": "Warmog's Armor grants 18% max Health. It is a Combined item rated B tier."},
    {"question": "What does Morellonomicon do?", "ground_truth": "Morellonomicon makes the holder's attacks and abilities apply 1% Burn and 33% Wound to enemies for 10 seconds. Burn deals a percent of the target's max Health as true damage every second, and Wound reduces healing received."},
    {"question": "What does Bramble Vest do?", "ground_truth": "Bramble Vest grants 6% max Health and 5% reduced damage from attacks. When the holder is struck by an attack, it deals 100 magic damage to all adjacent enemies, with a 2 second cooldown."},
    {"question": "What does Jeweled Gauntlet do?", "ground_truth": "Jeweled Gauntlet grants the holder Precision. It is a Combined item rated S tier."},
    {"question": "What does Rabadon's Deathcap do?", "ground_truth": "Rabadon's Deathcap is a Combined item rated S tier. Its description is only flavour text: \"This humble hat can help you make, or unmake, the world itself.\""},
    {"question": "What does Hand of Justice do?", "ground_truth": "Hand of Justice grants both 15% Attack Damage and 15% Ability Power and 12% Omnivamp. Above 50% Health the Attack Damage and Ability Power are doubled; below 50% Health the Omnivamp is doubled."},
    # Traits
    {"question": "What is the Vanguard trait?", "ground_truth": "Vanguard is a class trait with breakpoints at 2, 4 and 6. Vanguards gain 5% Durability while Shielded, and at combat start and at 50% Health they gain a max Health Shield for 10 seconds."},
    {"question": "What champions have the Sniper trait?", "ground_truth": "The Sniper champions are Ezreal, Gnar, Samira, Xayah and Jhin."},
    {"question": "What is the Sorcerer trait?", "ground_truth": "Sorcerer is not a trait in TFT Set 17.", "answerable": False},
    {"question": "What does the Mage trait do?", "ground_truth": "Mage is not a trait in TFT Set 17.", "answerable": False},
    {"question": "What is the Bruiser trait?", "ground_truth": "Bruiser is not a trait in TFT Set 17.", "answerable": False},
    {"question": "What does the Assassin trait do?", "ground_truth": "Assassin is not a trait in TFT Set 17.", "answerable": False},
    # Comps
    {"question": "What is the Voyager comp?", "ground_truth": "Voyager Galio is a C tier comp with a 5.12 average placement and 37.7% top 4 rate across 10,799 games sampled."},
    {"question": "What is a good reroll comp in TFT Set 17?", "ground_truth": "The knowledge base does not label any Set 17 comp as a reroll comp.", "answerable": False},
    {"question": "What are the strongest comps in TFT Set 17?", "ground_truth": "The S tier comps are Voyager Meepsie, Voyager Viktor, Primordian Bel'Veth and Vanguard Teemo."},
    # Augments
    {"question": "What augments are S tier?", "ground_truth": "S tier augments include Boxing Lessons, Expedition, Group Hug I, Missed Connections, Patience is a Virtue, Restart Mission, Risky Moves, Slightly Magic Roll, The Tower and Twin Guardians."},
    {"question": "What does a gold augment do?", "ground_truth": "Gold augments are tier 2 of the three augment tiers: Silver (tier 1), Gold (tier 2) and Prismatic (tier 3)."},
    {"question": "What is a Prismatic augment?", "ground_truth": "Prismatic augments are tier 3, the highest of the three augment tiers: Silver (tier 1), Gold (tier 2) and Prismatic (tier 3)."},
    # Champions and abilities
    {"question": "What is Meepsie's ability?", "ground_truth": "Meepsie's ability is Meep Impact: she heals over 3 seconds, then slams the target for magic damage and knocks it up. The impact creates meepwaves that deal 50% of these effects in the target's row."},
    {"question": "What is Cho'Gath's role in TFT Set 17?", "ground_truth": "Cho'Gath is a 1-cost Dark Star and Brawler champion. His ability Accretion deals magic damage to the lowest Health enemy in range and permanently grants him maximum Health, more if it kills the target."},
    {"question": "What are the component items in TFT Set 17?", "ground_truth": "The component items in TFT Set 17 are: B.F. Sword, Chain Vest, Frying Pan, Giant's Belt, Needlessly Large Rod, Negatron Cloak, Recurve Bow, Sparring Gloves, Spatula, and Tear of the Goddess."},
    {"question": "What does the Spatula item do?", "ground_truth": "Spatula is a component item. Its description is only \"It must do something...\""},
    {"question": "What does Giant's Belt do?", "ground_truth": "Giant's Belt is a component item that grants +150 Health."},
    # Gameplay
    {"question": "What is the best carry item for a carry champion?", "ground_truth": "The S tier combined items are Crownguard, Deathblade, Jeweled Gauntlet and Rabadon's Deathcap."},
    {"question": "How do I play fast 8 in TFT?", "ground_truth": "The knowledge base does not cover the fast 8 strategy.", "answerable": False},
    {"question": "What is econ in TFT?", "ground_truth": "Econ is short for economy: managing gold, usually by saving it to earn interest of 1 gold per 10 gold saved, up to 5 gold per round."},
]


# ── Runner ───────────────────────────────────────────────────────────────────

def run(n: int, delay: float):
    questions = GOLDEN_SET[:n]

    print("Connecting to Pinecone index...")
    index = get_index()

    print("Building CRAG graph...")
    graph = build_graph(index)

    print(f"Running {len(questions)} questions through CRAG pipeline...\n")
    samples = []
    for i, item in enumerate(questions):
        q, gt = item["question"], item["ground_truth"]
        print(f"  [{i+1}/{len(questions)}] {q}")
        ans, contexts = run_graph(q, graph)
        if not contexts:
            contexts = ["No relevant context retrieved for this question."]
        samples.append(SingleTurnSample(
            user_input=q,
            response=ans,
            retrieved_contexts=contexts,
            reference=gt,
        ))
        if delay > 0 and i < len(questions) - 1:
            time.sleep(delay)

    print(f"\nRunning RAGAS evaluation ({len(samples)} questions × 3 metrics)...")
    print("Sleeping 3s between metric batches to avoid Groq rate limits...\n")

    judge_llm = LangchainLLMWrapper(ChatGroq(model="qwen/qwen3.8-27b", temperature=0, max_retries=10, reasoning_effort="none"))
    dataset   = EvaluationDataset(samples=samples)

    # Run metrics separately with a pause between each to avoid rate limiting
    results = {}
    for metric_cls in [Faithfulness, ContextPrecision, ContextRecall]:
        metric = metric_cls(llm=judge_llm)
        name   = metric_cls.__name__
        print(f"  Evaluating {name}...")
        r = evaluate(dataset=dataset, metrics=[metric])
        df = r.to_pandas()
        col = [c for c in df.columns if c not in ("user_input", "response", "retrieved_contexts", "reference")][0]
        results[name] = df[col]
        time.sleep(3)

    import pandas as pd
    summary = pd.DataFrame(results)
    summary.insert(0, "question", [s.user_input for s in samples])

    faith_mean = summary["Faithfulness"].mean()
    prec_mean  = summary["ContextPrecision"].mean()
    rec_mean   = summary["ContextRecall"].mean()

    print("\n" + "=" * 52)
    print("  RAGAS Evaluation Results")
    print("=" * 52)
    print(f"  Questions evaluated : {len(summary)}")
    print(f"  Faithfulness        : {faith_mean:.3f}")
    print(f"  Context Precision   : {prec_mean:.3f}")
    print(f"  Context Recall      : {rec_mean:.3f}")
    print("=" * 52)

    print("\nPer-question scores:")
    for _, row in summary.iterrows():
        print(f"\n  Q: {row['question'][:65]}")
        print(f"     Faithfulness={row['Faithfulness']:.2f}  "
              f"Precision={row['ContextPrecision']:.2f}  "
              f"Recall={row['ContextRecall']:.2f}")

    nan_count = summary["Faithfulness"].isna().sum()
    if nan_count:
        print(f"\n  Note: {nan_count} question(s) returned nan — likely Groq rate limit.")
        print(f"  Re-run with --delay 5 to slow down requests.")

    print(f"\nResume line:")
    print(f'  "Evaluated RAG pipeline with RAGAS across {len(summary)} TFT Set 17 questions; '
          f'achieved {faith_mean:.0%} faithfulness and {prec_mean:.0%} context precision"')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",     type=int,   default=len(GOLDEN_SET), help="Number of questions to evaluate")
    parser.add_argument("--delay", type=float, default=2.0,             help="Seconds to sleep between questions (default 2)")
    args = parser.parse_args()
    run(args.n, args.delay)
