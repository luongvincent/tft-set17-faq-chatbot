"""
Reward for item-pick GRPO. The model answers with <answer>A|B|C</answer>; reward is rank-based on the comp's real
average placement (lower is better): best 1.0, middle 0.0, worst -0.5, invalid -1.0. Invalid is strictly the worst
outcome, so the model can never gain by dodging a pick. Run `python grpo/rewards.py` for the self-check.
"""

import re

ANSWER = re.compile(r"<answer>\s*([ABC])\s*</answer>")
RANK_REWARD = (1.0, 0.0, -0.5)  # by placement rank, best first
INVALID = -1.0


def parse(text):
    """Index 0-2 of the chosen option, or None. The last <answer> tag wins."""
    m = ANSWER.findall(text)
    return "ABC".index(m[-1]) if m else None


def reward(text, avgs):
    pick = parse(text)
    if pick is None:
        return INVALID
    return RANK_REWARD[sorted(avgs).index(avgs[pick])]


def placement_reward(completions, avgs, **kwargs):
    """TRL reward function: completions are chat messages; avgs is the extra dataset column."""
    return [reward(c[0]["content"], a) for c, a in zip(completions, avgs)]


def format_reward(completions, **kwargs):
    """Small bonus for a parseable answer so early training gets signal even when picks are random."""
    return [0.1 if parse(c[0]["content"]) is not None else 0.0 for c in completions]


if __name__ == "__main__":
    avgs = [4.2, 3.8, 4.6]  # best = B, middle = A, worst = C
    assert reward("because. <answer>B</answer>", avgs) == 1.0
    assert reward("<answer>A</answer>", avgs) == 0.0
    assert reward("<answer>C</answer>", avgs) == -0.5
    assert reward("no tag", avgs) == INVALID == min(RANK_REWARD + (INVALID,)) and INVALID < RANK_REWARD[-1]
    assert reward("<answer>D</answer>", avgs) == INVALID           # outside A-C
    assert reward("<answer>A</answer> then <answer>B</answer>", avgs) == 1.0  # last tag wins
    assert placement_reward([[{"content": "<answer>B</answer>"}]], [avgs]) == [1.0]
    assert format_reward([[{"content": "x"}], [{"content": "<answer>A</answer>"}]]) == [0.0, 0.1]
    print("rewards selftest passed")
