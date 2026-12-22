"""Self-test for the metric functions on hand-made rankings.  Run: python benchmark/test_retrieval_metrics.py"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrieval_metrics import hit_at_k, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank, rrf_rank

import numpy as np

ranked = ["a", "b", "c", "d", "e"]

# single group, relevant at rank 3
g = [{"c"}]
assert recall_at_k(ranked, g, 1) == 0 and recall_at_k(ranked, g, 3) == 1
assert hit_at_k(ranked, g, 2) == 0 and hit_at_k(ranked, g, 3) == 1
assert reciprocal_rank(ranked, g) == 1 / 3
assert precision_at_k(ranked, g, 5) == 1 / 5
assert math.isclose(ndcg_at_k(ranked, g, 10), (1 / math.log2(4)) / 1)

# group with two acceptable chunks (item + Radiant copy): either satisfies it, both count for precision
g = [{"b", "d"}]
assert recall_at_k(ranked, g, 2) == 1 and reciprocal_rank(ranked, g) == 0.5
assert precision_at_k(ranked, g, 4) == 2 / 4

# list question: 3 groups, 2 found in top 5 -> recall 2/3; summary chunk "a" in every group -> recall 1 at k=1
g = [{"a"}, {"e"}, {"z"}]
assert math.isclose(recall_at_k(ranked, g, 5), 2 / 3) and recall_at_k(ranked, g, 1) == 1 / 3
g = [{"x", "a"}, {"y", "a"}]
assert recall_at_k(ranked, g, 1) == 1 and reciprocal_rank(ranked, g) == 1

# nothing relevant retrieved
g = [{"z"}]
assert reciprocal_rank(ranked, g) == 0 and recall_at_k(ranked, g, 5) == 0 and ndcg_at_k(ranked, g, 10) == 0

# perfect ranking -> nDCG 1
assert math.isclose(ndcg_at_k(ranked, [{"a"}, {"b"}], 10), 1.0)

# RRF: doc 0 is 1st in A and 3rd in B; doc 2 is 3rd in A and 1st in B -> tie, broken by A's rank
a, b = np.array([[0, 1, 2]]), np.array([[2, 1, 0]])
assert rrf_rank(a, b)[0].tolist() == [0, 2, 1]
# doc 1 is 2nd in A and 1st in B -> highest fused score
assert rrf_rank(a, np.array([[1, 2, 0]]))[0][0] == 1

print("all retrieval metric tests passed")
