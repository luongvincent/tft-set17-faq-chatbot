"""
Build item-pick prompts from the MetaTFT Set 17 aggregates and score the no-model baselines. Run from chatbot/:

  tft-faq-bot/venv/Scripts/python grpo/build_dataset.py            # writes data/raw/grpo/{train,test}.jsonl, prints baselines
  tft-faq-bot/venv/Scripts/python grpo/build_dataset.py --selftest

One prompt = a comp + 3 items that are standard craftable items ("Combined" in items.txt); the answer is the item with the
lowest average placement on that comp. A triple is kept only if the best item is >= Z standard errors better than both
others (placement SD assumed 2.3, SE = SD/sqrt(games)). Comps are split by name_string so near-duplicate comps (the same
carry listed twice) never land on both sides. Option order is shuffled per prompt.
"""

import argparse
import itertools
import json
import math
import os
import random
import re

RAW = os.path.join("data", "raw")
OUT = os.path.join(RAW, "grpo")
SD = 2.3          # placement standard deviation (measured about 2.0-2.3 in sufficiency.py)
Z = 2.0           # best item must beat each other by this many standard errors
MIN_GAMES = 2000
TEST_FRACTION = 0.2
LETTERS = "ABC"


def load_items_txt(path=os.path.join("data", "processed", "items.txt")):
    """name -> (category, description)"""
    out = {}
    for block in open(path, encoding="utf-8").read().split("\n---\n"):
        f = dict(re.findall(r"^(Item|Category|Description): (.*)$", block, re.M))
        if "Item" in f:
            out[f["Item"].strip()] = (f.get("Category", "").strip(), f.get("Description", "").strip())
    return out


def item_pool(lookup, items_txt):
    """apiName -> (display name, description) for standard craftable items only; unmapped items are dropped, not guessed."""
    pool = {}
    for it in lookup["items"]:
        name = it.get("name")
        if name in items_txt and items_txt[name][0] == "Combined":
            pool[it["apiName"]] = (name, items_txt[name][1])
    return pool


def clean(api):
    return re.sub(r"^TFT\d*_", "", api).replace("_", " ")


def comps_with_items(details, pool):
    """[{key, desc, items: {api: (games, avg)}}] for comps with >= 3 qualifying items"""
    out = []
    for c in details.values():
        items = {k: (v["count"], v["avg"]) for k, v in c["build_items"].items() if k in pool and v["count"] >= MIN_GAMES}
        if len(items) >= 3:
            units = ", ".join(clean(u) for u in c["units_string"].split(", ")[:9])
            out.append({"key": c["name_string"], "desc": f"{clean(c['name_string'].split(', ')[-1])} comp. Units: {units}",
                        "items": items})
    return out


def split_by_key(comps, seed=0):
    keys = sorted({c["key"] for c in comps})
    random.Random(seed).shuffle(keys)
    test = set(keys[:max(1, round(len(keys) * TEST_FRACTION))])
    return [c for c in comps if c["key"] not in test], [c for c in comps if c["key"] in test]


def clear_best(trio):
    """trio: [(api, games, avg)]; returns the best api if it beats both others by >= Z SE, else None."""
    s = sorted(trio, key=lambda t: t[2])
    for o in s[1:]:
        se = SD * math.sqrt(1 / s[0][1] + 1 / o[1])
        if (o[2] - s[0][2]) / se < Z:
            return None
    return s[0][0]


def make_prompts(comps, pool, seed=0):
    rng = random.Random(seed)
    rows = []
    for c in comps:
        for trio in itertools.combinations(c["items"], 3):
            best = clear_best([(a, *c["items"][a]) for a in trio])
            if best is None:
                continue
            order = list(trio)
            rng.shuffle(order)
            opts = "\n".join(f"{LETTERS[i]}) {pool[a][0]}: {pool[a][1]}" for i, a in enumerate(order))
            rows.append({
                "comp": c["key"],
                "prompt": f"{c['desc']}\nWhich item gives this comp the best placement?\n{opts}\n"
                          f"Answer with one short reason, then <answer>X</answer> where X is A, B or C.",
                "options": [pool[a][0] for a in order],
                "avgs": [c["items"][a][1] for a in order],
                "games": [c["items"][a][0] for a in order],
                "apis": order,
                "best": order.index(best),
            })
    return rows


def baselines(train_comps, test_rows):
    """Accuracy of: random, global item ranking from TRAIN comps only. 'hard' = triples where the comp's best != global pick."""
    tot, cnt = {}, {}
    for c in train_comps:
        for a, (n, avg) in c["items"].items():
            tot[a] = tot.get(a, 0) + n * avg
            cnt[a] = cnt.get(a, 0) + n
    glob = {a: tot[a] / cnt[a] for a in tot}
    hit = hard = hard_hit = seen = 0
    for r in test_rows:
        known = [glob.get(a) for a in r["apis"]]
        pick = min(range(3), key=lambda i: glob.get(r["apis"][i], 99.0))  # unseen item = worst
        seen += all(k is not None for k in known)
        ok = pick == r["best"]
        r["hard"] = not ok  # the comp's best item differs from the global pick: only comp-specific reasoning gets these right
        hit += ok
        hard += not ok
    return {"n": len(test_rows), "random": 1 / 3, "global_ranking": hit / len(test_rows) if test_rows else 0.0,
            "hard_n": hard, "items_seen_in_train": seen / len(test_rows) if test_rows else 0.0}


def selftest():
    trio = [("a", 10000, 3.5), ("b", 10000, 4.5), ("c", 10000, 5.5)]
    assert clear_best(trio) == "a"
    assert clear_best([("a", 100, 4.0), ("b", 100, 4.05), ("c", 100, 5.0)]) is None   # noise-level gap
    comps = [{"key": f"k{i}", "desc": "d", "items": {}} for i in range(10)]
    tr, te = split_by_key(comps)
    assert len(te) == 2 and not {c["key"] for c in tr} & {c["key"] for c in te}
    pool = {k: (k.upper(), "x") for k in "abc"}
    rows = make_prompts([{"key": "k", "desc": "d", "items": {"a": (10000, 3.5), "b": (10000, 4.5), "c": (10000, 5.5)}}], pool)
    assert len(rows) == 1 and rows[0]["options"][rows[0]["best"]] == "A" and min(rows[0]["avgs"]) == 3.5
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    with open(os.path.join(RAW, "metatft_lookup_items.json"), encoding="utf-8") as f:
        lookup = json.load(f)
    with open(os.path.join(RAW, "metatft_comps_data.json"), encoding="utf-8") as f:
        details = json.load(f)["results"]["data"]["cluster_details"]
    pool = item_pool(lookup, load_items_txt())
    comps = comps_with_items(details, pool)
    train_c, test_c = split_by_key(comps, args.seed)
    train, test = make_prompts(train_c, pool, args.seed), make_prompts(test_c, pool, args.seed + 1)
    base = baselines(train_c, test)  # also tags each test row with "hard"
    os.makedirs(OUT, exist_ok=True)
    for name, rows in (("train", train), ("test", test)):
        with open(os.path.join(OUT, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"item pool: {len(pool)} standard items | comps: {len(comps)} ({len(train_c)} train / {len(test_c)} test groups)")
    print(f"prompts: {len(train)} train, {len(test)} test | best-letter spread (test): "
          f"{[sum(r['best'] == i for r in test) for i in range(3)]}")
    print("baselines on held-out comps:", json.dumps(base, indent=1))


if __name__ == "__main__":
    main()
