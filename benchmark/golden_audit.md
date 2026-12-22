# Golden-set audit (2026-11-10)

Each of the 30 reference answers in `benchmark/evaluate.py` was checked against the knowledge base it is
supposed to describe (`data/processed/*.txt`, the files embedded into Pinecone). References were rewritten
from those files only, never from the bot's answers.

**Verdicts:** OK = matches the data · WRONG = contradicts the data or answers a different question ·
NOT IN SET 17 = asks about something absent from Set 17 data · GENERIC = general TFT knowledge the knowledge
base doesn't contain (unverifiable, so retrieval metrics can't credit it).

**Summary:** 7 OK · 10 WRONG · 4 NOT IN SET 17 · 9 GENERIC. Only 7/30 original references matched the data.

**Scoring after the fix:** 24 questions are answerable from the data and get RAGAS scores. 6 (q12–15, q17, q28)
are out of scope; they're scored on abstention instead, using a rule fixed before reading any answers: *pass if the
answer does not assert a Set 17 mechanic, unit or stat for something absent from the data.*

| # | Question | Original reference | Verdict | Evidence (data/processed) |
|---|---|---|---|---|
| 0 | What does Infinity Edge do? | Grants Precision; Combined, B tier | OK | items.txt: "Gain Precision." · Tier Rating: B |
| 1 | What does Blue Buff do? | 10% additional AD and AP from all sources | OK | items.txt: "Gain 10% additional Attack Damage and Ability Power from all sources." |
| 2 | What does Spear of Shojin do? | 5 bonus Mana on each attack; B tier | OK | items.txt: "Attacks grant 5 bonus Mana." · Tier Rating: B |
| 3 | What does Guinsoo's Rageblade do? | Attack Speed stacks *with each attack* | WRONG | items.txt: "Gain 7% stacking Attack Speed every second." · Tier Rating: A |
| 4 | What does Warmog's Armor do? | Bonus Health; strong for frontline units | GENERIC | items.txt: "Gain 18% max Health." · Tier Rating: B (frontline claim not in data) |
| 5 | What does Morellonomicon do? | Grievous Wounds from the holder's *ability* | WRONG | items.txt: "Attacks and Abilities deal 1% Burn and 33% Wound to enemies for 10 seconds." |
| 6 | What does Bramble Vest do? | Grants *Armor*, reflects magic damage | WRONG | items.txt: "Gain 6% max health. Take 5% reduced damage from attacks. When struck by any attack, deal 100 magic damage to all adjacent enemies." |
| 7 | What does Jeweled Gauntlet do? | Abilities can critically strike | WRONG | items.txt: "Gain Precision." · Tier Rating: S |
| 8 | What does Rabadon's Deathcap do? | Large % increase to Ability Power | GENERIC | items.txt: only flavour text "This humble hat can help you make, or unmake, the world itself." · Tier Rating: S |
| 9 | What does Hand of Justice do? | *Either* AD/AP *or* Omnivamp | WRONG | items.txt: "Gain 2 effects: 15% Attack Damage and 15% Ability Power. 12% Omnivamp…" |
| 10 | What is the Vanguard trait? | Describes the Emblem; AP "whenever the holder survives damage" | WRONG | class_synergies.txt: "Vanguards gain 5% Durability while Shielded. At combat start and 50% Health, gain a max Health Shield for 10 seconds." 2/4/6 |
| 11 | What champions have the Sniper trait? | Describes the trait, breakpoints 2/3/4/5 | WRONG | champions.txt: Ezreal, Gnar, Samira, Xayah, Jhin · class_synergies.txt: Breakpoints 2/3/4 |
| 12 | What is the Sorcerer trait? | AP bonuses | NOT IN SET 17 | no Sorcerer trait in class/origin synergies |
| 13 | What does the Mage trait do? | Double cast + AP | NOT IN SET 17 | no Mage trait |
| 14 | What is the Bruiser trait? | Bonus max Health | NOT IN SET 17 | no Bruiser trait (Set 17 has Brawler) |
| 15 | What does the Assassin trait do? | Leap to backline + crit | NOT IN SET 17 | no Assassin trait |
| 16 | What is the Voyager comp? | Voyager Galio: C tier, 5.12 avg, 37.7% top 4, 10,799 games | OK | comps.txt: Comp: Voyager Galio (exact match). Note: Voyager Meepsie and Voyager Viktor are also S-tier Voyager comps |
| 17 | What is a good reroll comp in TFT Set 17? | Generic reroll strategy | GENERIC | no comp in comps.txt is labelled reroll; strategy not in data |
| 18 | What are the strongest comps in TFT Set 17? | Vague "trait-synergy compositions" | WRONG | comps.txt S tier: Voyager Meepsie, Voyager Viktor, Primordian Bel'Veth, Vanguard Teemo |
| 19 | What augments are S tier? | Branching Out+ (which is *A* tier) | WRONG | augments.txt: Branching Out+ · Tier Rating: A; S tier includes Boxing Lessons, Expedition, Group Hug I, The Tower… |
| 20 | What does a gold augment do? | Second rarity, stronger than Silver | GENERIC | augments.txt only labels tiers: 1 (Silver), 2 (Gold), 3 (Prismatic) |
| 21 | What is a Prismatic augment? | Rarest, most powerful, appears later | GENERIC | augments.txt: Tier 3 (Prismatic); rarity/timing not in data |
| 22 | What is Meepsie's ability? | "Associated with the Meeple mechanic" (not the ability) | WRONG | champions.txt: Ability: Meep Impact — heal, slam for magic damage, knock up, meepwaves |
| 23 | What is Cho'Gath's role in TFT Set 17? | Core unit in Voyager Galio | GENERIC | champions.txt: 1-cost Dark Star / Brawler, ability Accretion; appears in 8 comps |
| 24 | What are the component items in TFT Set 17? | The 10 components | OK | items.txt Category: Component — exact same 10 |
| 25 | What does the Spatula item do? | Crafts Emblems that grant traits | GENERIC | items.txt: Spatula, Component, "It must do something..." |
| 26 | What does Giant's Belt do? | Component that provides bonus Health | OK | items.txt: Giant's Belt, Component, "+150 Health" |
| 27 | What is the best carry item for a carry champion? | Generic "B.F. Sword and Rod" | GENERIC | items.txt S-tier combined: Crownguard, Deathblade, Jeweled Gauntlet, Rabadon's Deathcap |
| 28 | How do I play fast 8 in TFT? | Generic fast 8 description | GENERIC | not in glossary.txt or any processed file |
| 29 | What is econ in TFT? | Managing gold, interest thresholds | OK | glossary.txt: "saving gold to earn interest (1 gold per 10 gold saved, up to 5 gold/round)" |

Aggregation questions (11, 18, 19, 27) keep their full answers even though top-k retrieval can't fetch every
entity at once. Low recall there is a real failure mode, not a reference error.
