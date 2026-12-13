"""Loading of HateXplain and aggregation of annotator labels and rationales.

HateXplain (Mathew et al., AAAI 2021) provides, for every post, three
annotator labels (hatespeech, offensive, normal) and a binary token mask for
each annotator who assigned a toxic label. Normal posts therefore carry no
rationale vectors, and toxic posts carry two or three, depending on how many
annotators judged the post toxic.

Two aggregation decisions are made here.

Label. The gold label is the majority over the three annotators; posts on
which all three disagree are marked ``undecided`` and excluded. This follows
``Preprocess/dataCollect.py::get_annotated_data`` in the official repository.

Rationale. The default gold rationale is the union of the available masks,
which is the rule used in ``Explainability_Calculation_NB.ipynb`` of the
official repository and therefore the rule under which the published
baseline plausibility scores were obtained. A majority rule (a token is
part of the rationale when at least two annotators marked it) is provided
for robustness analysis. Because a post carries at most three masks, this
rule coincides with a majority over the annotators who supplied a mask, and
for posts with only two masks it equals their intersection.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from . import LABELS, TOXIC_LABELS

Aggregation = Literal["union", "majority"]
DEFAULT_AGGREGATION: Aggregation = "union"


@dataclass
class Post:
    post_id: str
    tokens: list[str]
    annotator_labels: list[str]
    label: str  # majority label or "undecided"
    masks: list[list[int]]  # raw annotator rationale masks
    targets: list[list[str]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.tokens)

    @property
    def is_toxic(self) -> bool:
        return self.label in TOXIC_LABELS

    @property
    def agreement(self) -> int:
        """Number of annotators who agree with the majority label (2 or 3)."""
        return Counter(self.annotator_labels).most_common(1)[0][1]

    def gold_mask(self, aggregation: Aggregation = DEFAULT_AGGREGATION) -> list[int]:
        return aggregate_rationales(self.masks, len(self.tokens), aggregation)


def majority_label(labels: list[str]) -> str:
    top, count = Counter(labels).most_common(1)[0]
    return top if count >= 2 else "undecided"


def aggregate_rationales(masks: list[list[int]], n_tokens: int,
                         aggregation: Aggregation = DEFAULT_AGGREGATION) -> list[int]:
    """Aggregate per-annotator binary masks into one gold mask.

    An empty list of masks (the normal-post case) yields an all-zero mask under
    every rule; downstream evaluation treats such posts separately rather than
    as instances with an empty gold rationale.
    """
    valid = [m for m in masks if len(m) == n_tokens and (not m or m[0] != -1)]
    if not valid:
        return [0] * n_tokens
    votes = [sum(col) for col in zip(*valid)]
    if aggregation == "union":
        return [int(v > 0) for v in votes]
    if aggregation == "majority":
        return [int(v >= 2) for v in votes]
    raise ValueError(f"unknown aggregation rule: {aggregation}")


def load_posts(dataset_path: str | Path) -> dict[str, Post]:
    with open(dataset_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    posts = {}
    for pid, rec in raw.items():
        labels = [a["label"] for a in rec["annotators"]]
        posts[pid] = Post(
            post_id=pid,
            tokens=list(rec["post_tokens"]),
            annotator_labels=labels,
            label=majority_label(labels),
            masks=[list(m) for m in rec["rationales"]],
            targets=[a.get("target", []) for a in rec["annotators"]],
        )
    return posts


def load_split(dataset_path: str | Path, divisions_path: str | Path,
               split: str = "test", drop_undecided: bool = True) -> list[Post]:
    """Return the posts of an official split, in the order of the split file."""
    posts = load_posts(dataset_path)
    with open(divisions_path, encoding="utf-8") as fh:
        ids = json.load(fh)[split]
    out = [posts[i] for i in ids if i in posts]
    if drop_undecided:
        out = [p for p in out if p.label != "undecided"]
    return out


def stratified_sample(posts: list[Post], n: int, seed: int = 13) -> list[Post]:
    """Draw a label-stratified sample whose class proportions match ``posts``.

    The pilot uses this sample to check prompt parsing and metric code before
    the full test split is processed; a fixed seed makes the subset
    reproducible across model runs.
    """
    rng = random.Random(seed)
    by_label = {lab: [p for p in posts if p.label == lab] for lab in LABELS}
    total = sum(len(v) for v in by_label.values())
    quotas = {lab: round(n * len(v) / total) for lab, v in by_label.items()}
    # correct rounding drift on the largest class
    drift = n - sum(quotas.values())
    largest = max(quotas, key=lambda k: len(by_label[k]))
    quotas[largest] += drift
    sample = []
    for lab in LABELS:
        sample.extend(rng.sample(by_label[lab], quotas[lab]))
    rng.shuffle(sample)
    return sample


def select_demonstrations(train_posts: list[Post], k_per_class: int = 1,
                          seed: int = 13, max_tokens: int = 40,
                          min_agreement: int = 3) -> list[Post]:
    """Select few-shot demonstrations from the training split.

    Demonstrations are restricted to posts with unanimous labels and moderate
    length, so that each example presents an unambiguous label and a
    readable rationale. Selection is random within these constraints and
    balanced across the three classes; test posts are never eligible.
    """
    rng = random.Random(seed)
    demos = []
    for lab in LABELS:
        pool = [p for p in train_posts
                if p.label == lab and p.agreement >= min_agreement
                and 8 <= len(p.tokens) <= max_tokens
                and (lab == "normal" or sum(p.gold_mask()) > 0)]
        demos.extend(rng.sample(pool, k_per_class))
    rng.shuffle(demos)
    return demos


def mask_to_spans(mask: list[int]) -> list[tuple[int, int]]:
    """Convert a binary mask into half-open contiguous spans [start, end)."""
    spans, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(mask)))
    return spans
