"""
Is the Riot data enough for a GRPO item-pick reward? Counts games per (carry unit, item) cell by lobby tier.
Reads raw matches in data/raw/riot/matches, so it works on a partial pull. Run from chatbot/:

  tft-faq-bot/venv/Scripts/python grpo/sufficiency.py [--since 2026-11-16]
  tft-faq-bot/venv/Scripts/python grpo/sufficiency.py --selftest

Carry = the unit holding the most items (needs >= 2). A cell = (carry, item on that carry), one count per player-game.
Two cells are only worth comparing if their mean placements differ by >= Z standard errors; with placement SD about 2.3,
a 0.05 margin would need thousands of games per cell, so the check uses the SE instead of a fixed margin.
"""

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect import OUT, parse_match  # noqa: E402

Z = 2.0               # items count as distinguishable if |mean diff| >= Z * combined SE
MIN_N = 30            # games per cell before its mean is used at all
NEED_CARRIES = 10     # go: this many carries need a usable triple
NEED_PROMPTS = 100    # go: and this many distinguishable (best, 2 others) triples in total


def carry_cells(row):
    """[(carry, item)] for one player-game, or [] if no unit holds >= 2 items."""
    best = max(row["units"], key=lambda u: len(u["items"]), default=None)
    if not best or len(best["items"]) < 2:
        return []
    return [(best["id"], i) for i in set(best["items"])]


def collect_cells(rows):
    cells = defaultdict(list)  # (tier, carry, item) -> placements
    for r in rows:
        for carry, item in carry_cells(r):
            cells[(r["lobby"], carry, item)].append(r["placement"])
    return cells


def stats(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return n, m, sd


def usable_prompts(cells, tier):
    """Per carry: count (item_a, item_b, item_c) triples where the best beats both others by >= Z SE; returns {carry: n}."""
    by_carry = defaultdict(list)
    for (t, carry, item), xs in cells.items():
        if t == tier and len(xs) >= MIN_N:
            n, m, sd = stats(xs)
            by_carry[carry].append((m, sd / math.sqrt(n)))
    out = {}
    for carry, items in by_carry.items():
        k = 0
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                for c in range(b + 1, len(items)):
                    t3 = sorted((items[a], items[b], items[c]))  # lowest mean placement = best
                    if all((t3[j][0] - t3[0][0]) / max(math.hypot(t3[0][1], t3[j][1]), 1e-9) >= Z for j in (1, 2)):
                        k += 1
        if k:
            out[carry] = k
    return out


def report(rows):
    cells = collect_cells(rows)
    tiers = sorted({t for t, _, _ in cells}, key=str)
    games = {t: len({r["match_id"] for r in rows if r["lobby"] == t}) for t in tiers}
    print(f"{len(rows)} player-games from {len({r['match_id'] for r in rows})} matches; games by lobby: {games}")
    verdict = {}
    for t in tiers:
        xs = [v for (tt, _, _), v in cells.items() if tt == t]
        sizes = [len(v) for v in xs]
        sds = [stats(v)[2] for v in xs if len(v) >= MIN_N]
        prompts = usable_prompts(cells, t)
        print(f"\n[{t}] cells={len(xs)}  >=30 games: {sum(s >= 30 for s in sizes) / len(xs):.0%}"
              f"  >=100 games: {sum(s >= 100 for s in sizes) / len(xs):.0%}  max cell: {max(sizes)}"
              f"  median placement SD (cells>=30): {sorted(sds)[len(sds) // 2]:.2f}" if sds else
              f"\n[{t}] cells={len(xs)}  no cell has {MIN_N}+ games")
        print(f"      carries with a distinguishable item triple: {len(prompts)}  total triples: {sum(prompts.values())}")
        verdict[t] = (len(prompts), sum(prompts.values()))
    tier = "CHALLENGER"
    nc, nt = verdict.get(tier, (0, 0))
    go = nc >= NEED_CARRIES and nt >= NEED_PROMPTS
    why = (f"{tier}: {nc} carries / {nt} distinguishable triples (need {NEED_CARRIES} / {NEED_PROMPTS}, "
           f"min {MIN_N} games per cell, {Z:.0f} SE apart)")
    print(f"\n{'GO' if go else 'NO-GO'}: {why}")
    return go


def selftest():
    def row(lobby, place, carry, items):
        return {"match_id": f"{lobby}{place}{carry}", "lobby": lobby, "placement": place,
                "units": [{"id": carry, "items": items}, {"id": "other", "items": ["x"]}]}
    assert carry_cells(row("C", 1, "A", ["i1"])) == []                       # one item: not a carry
    assert sorted(carry_cells(row("C", 1, "A", ["i1", "i2"]))) == [("A", "i1"), ("A", "i2")]
    rows = ([row("CHALLENGER", 1, "A", ["good", "ok"])] * 40 + [row("CHALLENGER", 7, "A", ["bad", "ok"])] * 40)
    cells = collect_cells(rows)
    assert len(cells[("CHALLENGER", "A", "good")]) == 40 and len(cells[("CHALLENGER", "A", "ok")]) == 80
    n, m, sd = stats([1, 3])
    assert (n, m) == (2, 2) and abs(sd - math.sqrt(2)) < 1e-9
    assert usable_prompts(cells, "CHALLENGER") == {"A": 1}                   # good (1) vs ok (4) vs bad (7): one clear triple
    clean ={("T", "A", "a"): [1] * 30 + [2] * 30, ("T", "A", "b"): [5] * 60, ("T", "A", "c"): [7] * 60}
    assert usable_prompts(clean, "T") == {"A": 1}
    assert usable_prompts({("T", "A", "a"): [1] * 29, ("T", "A", "b"): [5] * 60, ("T", "A", "c"): [7] * 60}, "T") == {}
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", default="2026-11-16")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    since = int(datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    with open(os.path.join(OUT, "players.json"), encoding="utf-8") as f:
        players = json.load(f)
    folder = os.path.join(OUT, "matches")
    rows = []
    for name in sorted(os.listdir(folder)):
        if name.endswith(".json"):
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                rows += parse_match(json.load(f), players, since)
    report(rows)


if __name__ == "__main__":
    main()
