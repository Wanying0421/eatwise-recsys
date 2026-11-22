"""Ranking metrics for the EatWise evaluation (src/eval/).

Definitions follow the Shared Terminology doc:
- `recommended`: ranked list of recipe ids (best first).
- `relevant`: set of recipe ids the user liked in the test period
  (rating >= 4).
"""
import math


def recall_at_k(recommended, relevant, k=20):
    """Share of the user's relevant recipes that appear in the top-k."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended, relevant, k=10):
    """NDCG@k with binary relevance (higher when hits are ranked earlier)."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 2)  # rank 0 -> 1/log2(2) = 1
        for rank, item in enumerate(recommended[:k])
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / idcg


def evaluate_rankings(recommendations, relevant_by_user, k_ndcg=10, k_recall=20):
    """Average NDCG@k_ndcg and Recall@k_recall over users.

    recommendations: {user_id: [recipe_id, ...]} ranked lists (real or mock).
    relevant_by_user: {user_id: {recipe_id, ...}} from the test period.
    Users without relevant test items are skipped; users without a
    recommendation list count as an empty list.
    """
    ndcgs, recalls = [], []
    for user_id, relevant in relevant_by_user.items():
        if not relevant:
            continue
        ranked = recommendations.get(user_id, [])
        ndcgs.append(ndcg_at_k(ranked, relevant, k_ndcg))
        recalls.append(recall_at_k(ranked, relevant, k_recall))
    if not ndcgs:
        return {"ndcg": 0.0, "recall": 0.0, "n_users": 0}
    return {
        "ndcg": sum(ndcgs) / len(ndcgs),
        "recall": sum(recalls) / len(recalls),
        "n_users": len(ndcgs),
    }


def coverage_at_k(recommendations, catalog_size, k=10):
    """Share of the catalog that appears in at least one user's top-k (higher = less popularity-driven)."""
    if not catalog_size:
        return 0.0
    shown = set()
    for ranked in recommendations.values():
        shown.update(ranked[:k])
    return len(shown) / catalog_size


def personalization_at_k(recommendations, k=10, max_users=500, seed=0):
    """1 - mean pairwise Jaccard overlap of the users' top-k lists.

    0 = every user gets the same list (most-popular), close to 1 = every user
    gets a different list. Computed on at most `max_users` users (sampled with
    a fixed seed) because the number of pairs grows quadratically.
    """
    import random

    users = sorted(u for u, ranked in recommendations.items() if ranked)
    if len(users) < 2:
        return 0.0
    if len(users) > max_users:
        users = random.Random(seed).sample(users, max_users)
    tops = [set(recommendations[u][:k]) for u in users]
    total, pairs = 0.0, 0
    for i in range(len(tops)):
        for j in range(i + 1, len(tops)):
            union = tops[i] | tops[j]
            total += len(tops[i] & tops[j]) / len(union) if union else 1.0
            pairs += 1
    return 1.0 - total / pairs


if __name__ == "__main__":
    # Hand-checked examples.
    assert recall_at_k(["A", "B", "C"], {"A"}, 3) == 1.0
    assert ndcg_at_k(["A", "B", "C"], {"A"}, 10) == 1.0
    assert abs(ndcg_at_k(["B", "A", "C"], {"A"}, 10) - 1 / math.log2(3)) < 1e-9
    assert ndcg_at_k(["B", "C", "D"], {"A"}, 10) == 0.0
    assert recall_at_k(["A", "B", "C"], {"A", "D"}, 3) == 0.5
    assert recall_at_k(["A"], set(), 3) == 0.0
    same = {"u1": ["A", "B"], "u2": ["A", "B"]}
    assert personalization_at_k(same, 2) == 0.0
    assert personalization_at_k({"u1": ["A", "B"], "u2": ["C", "D"]}, 2) == 1.0
    assert coverage_at_k(same, 4, 2) == 0.5
    print("metrics.py: all checks passed")