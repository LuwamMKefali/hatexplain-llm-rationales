"""Model-free reference systems for plausibility.

These systems bound the plausibility scores from below and above without
requiring a GPU, and they serve as sanity checks for the metric code.

random_topk        k random tokens per post (chance level for k = 5).
random_gold_len    as many random tokens as the gold rationale has, which
                   isolates positional agreement from length agreement.
lexicon_topk       the k tokens with the highest smoothed rate of being
                   marked as rationale in the training split. This is a
                   frequency baseline: it shows how much of the human
                   rationale is recoverable from token identity alone,
                   for instance from slurs.
annotator_ceiling  each annotator's own mask scored against the union of the
                   remaining annotators, which estimates how far individual
                   humans agree with the aggregated reference.
"""

from __future__ import annotations

import random
from collections import Counter

from .data import Post


def random_topk(posts: list[Post], k: int = 5, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for p in posts:
        idx = set(rng.sample(range(len(p.tokens)), min(k, len(p.tokens))))
        out.append({"post_id": p.post_id, "system": f"random_top{k}", "setting": "reference",
                    "pred_label": None, "pred_mask": [int(i in idx) for i in range(len(p.tokens))]})
    return out


def random_gold_len(posts: list[Post], seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for p in posts:
        g = p.gold_mask()
        idx = set(rng.sample(range(len(p.tokens)), sum(g)))
        out.append({"post_id": p.post_id, "system": "random_union_length", "setting": "reference",
                    "pred_label": None, "pred_mask": [int(i in idx) for i in range(len(p.tokens))]})
    return out


def fit_lexicon(train_posts: list[Post], min_count: int = 5, alpha: float = 1.0) -> dict[str, float]:
    """Smoothed probability that a token type is marked, over toxic training posts."""
    seen, marked = Counter(), Counter()
    for p in train_posts:
        if not p.is_toxic:
            continue
        for t, m in zip(p.tokens, p.gold_mask()):
            seen[t.lower()] += 1
            marked[t.lower()] += m
    prior = sum(marked.values()) / max(1, sum(seen.values()))
    return {t: (marked[t] + alpha * prior) / (n + alpha) for t, n in seen.items() if n >= min_count}


def lexicon_topk(posts: list[Post], lexicon: dict[str, float], k: int = 5) -> list[dict]:
    out = []
    for p in posts:
        sc = [lexicon.get(t.lower(), 0.0) for t in p.tokens]
        idx = set(sorted(range(len(sc)), key=lambda i: sc[i])[-k:])
        out.append({"post_id": p.post_id, "system": f"lexicon_top{k}", "setting": "reference",
                    "pred_label": None, "pred_mask": [int(i in idx) for i in range(len(p.tokens))],
                    "soft_scores": sc})
    return out


def annotator_ceiling(posts: list[Post]):
    """Pairs (gold, prediction) of one annotator's mask against the others' union."""
    gold, pred = [], []
    for p in posts:
        ms = [m for m in p.masks if len(m) == len(p.tokens)]
        if len(ms) < 2:
            continue
        for i, m in enumerate(ms):
            rest = [x for j, x in enumerate(ms) if j != i]
            gold.append([int(any(c)) for c in zip(*rest)])
            pred.append(list(m))
    return gold, pred
