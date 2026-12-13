"""Classification, plausibility and faithfulness metrics.

Plausibility and faithfulness follow the definitions of the ERASER benchmark
(DeYoung et al., ACL 2020) as implemented in ``rationale_benchmark/metrics.py``
of its repository, which is also the implementation used by HateXplain. The
functions here re-implement the relevant parts without the file-format layer;
``tests/test_metrics.py`` checks numerical agreement with the original code.

Plausibility (agreement with human rationales)
  token F1  per-post precision, recall and F1 over rationale token positions,
            averaged over posts (ERASER ``token_prf`` / ``instance_macro``).
  IOU F1    a predicted span counts as a match when its intersection over
            union with some gold span is at least 0.5; precision and recall
            over spans are computed per post, averaged, and combined into F1
            (ERASER ``iou_scores`` / ``macro``).
  AUPRC     area under the precision-recall curve of soft token scores, for
            models that produce them (encoder attention); prompted LLMs
            produce hard rationales only.

Faithfulness (dependence of the prediction on the rationale)
  comprehensiveness = p(y | x) - p(y | x without r)
  sufficiency       = p(y | x) - p(y | r only)
where y is the label predicted on the full input. High comprehensiveness and
low sufficiency indicate a faithful rationale.
"""

from __future__ import annotations

import math
import random
from typing import Iterable, Sequence

from . import LABELS
from .data import mask_to_spans


# Classification ----------------------------------------------------------

def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str | None]) -> dict:
    """Accuracy, macro-F1 and per-class scores over the three labels.

    A missing or invalid prediction is kept as the class ``invalid``: it can
    never be correct, and it lowers recall of the true class without raising
    the precision of any real class.
    """
    pred = [p if p in LABELS else "invalid" for p in y_pred]
    n = len(y_true)
    acc = sum(t == p for t, p in zip(y_true, pred)) / n if n else float("nan")
    per_class = {}
    for lab in LABELS:
        tp = sum(t == lab and p == lab for t, p in zip(y_true, pred))
        fp = sum(t != lab and p == lab for t, p in zip(y_true, pred))
        fn = sum(t == lab and p != lab for t, p in zip(y_true, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(LABELS)
    return {"accuracy": acc, "macro_f1": macro_f1, "per_class": per_class,
            "invalid_rate": pred.count("invalid") / n if n else float("nan")}


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str | None]) -> list[list[int]]:
    cols = list(LABELS) + ["invalid"]
    pred = [p if p in LABELS else "invalid" for p in y_pred]
    return [[sum(t == r and p == c for t, p in zip(y_true, pred)) for c in cols] for r in LABELS]


# Plausibility -----------------------------------------------------------

def _f1(p: float, r: float) -> float:
    return 0.0 if p == 0 or r == 0 else 2 * p * r / (p + r)


def token_prf(gold_masks: Sequence[Sequence[int]], pred_masks: Sequence[Sequence[int]]) -> dict:
    """Instance-macro token precision, recall and F1 (ERASER ``token_prf``).

    Following ERASER, an instance contributes when it has a gold or a
    predicted rationale; with an empty prediction its precision is zero.
    """
    ps, rs, fs = [], [], []
    for g, p in zip(gold_masks, pred_masks):
        gs = {i for i, v in enumerate(g) if v}
        pset = {i for i, v in enumerate(p) if v}
        if not gs and not pset:
            continue
        prec = len(gs & pset) / len(pset) if pset else 0.0
        rec = len(gs & pset) / len(gs) if gs else 0.0
        ps.append(prec)
        rs.append(rec)
        fs.append(_f1(prec, rec))
    n = len(fs)
    return {"precision": sum(ps) / n if n else 0.0, "recall": sum(rs) / n if n else 0.0,
            "f1": sum(fs) / n if n else 0.0, "n": n}


def iou_f1(gold_masks: Sequence[Sequence[int]], pred_masks: Sequence[Sequence[int]],
           threshold: float = 0.5, merge_pred: bool = True) -> dict:
    """Span-level partial-match F1 (ERASER ``partial_match_score``).

    Returns both the macro variant (per-instance precision and recall,
    averaged, then combined) and the micro variant (pooled counts).

    With ``merge_pred`` (default) contiguous predicted tokens form one span.
    With ``merge_pred=False`` every predicted token is a span of its own,
    which is how ``testing_with_rational.py`` of the HateXplain repository
    writes top-k rationales (one ``start_token``/``end_token`` pair per
    selected token); this setting reproduces the convention behind the
    published IOU F1 of the encoder baselines and is markedly stricter,
    because a single token reaches IOU >= 0.5 only against gold spans of
    at most two tokens.
    """
    tp_total = n_pred_total = n_gold_total = 0
    macro_p, macro_r = [], []
    for g, p in zip(gold_masks, pred_masks):
        gspans = mask_to_spans(list(g))
        pspans = mask_to_spans(list(p)) if merge_pred else [(i, i + 1) for i, v in enumerate(p) if v]
        if not gspans and not pspans:
            continue
        tp = 0
        for ps, pe in pspans:
            best = 0.0
            for gs, ge in gspans:
                inter = max(0, min(pe, ge) - max(ps, gs))
                union = (pe - ps) + (ge - gs) - inter
                best = max(best, inter / union if union else 0.0)
            tp += int(best >= threshold)
        tp_total += tp
        n_pred_total += len(pspans)
        n_gold_total += len(gspans)
        if gspans:
            macro_r.append(tp / len(gspans))
        if pspans:
            macro_p.append(tp / len(pspans))
    mp = sum(macro_p) / len(macro_p) if macro_p else 0.0
    mr = sum(macro_r) / len(macro_r) if macro_r else 0.0
    up = tp_total / n_pred_total if n_pred_total else 0.0
    ur = tp_total / n_gold_total if n_gold_total else 0.0
    return {"macro": {"precision": mp, "recall": mr, "f1": _f1(mp, mr)},
            "micro": {"precision": up, "recall": ur, "f1": _f1(up, ur)}, "threshold": threshold}


def auprc(gold_masks: Sequence[Sequence[int]], soft_scores: Sequence[Sequence[float]]) -> float:
    """Mean per-instance area under the precision-recall curve (ERASER ``_auprc``)."""
    from sklearn.metrics import auc, precision_recall_curve
    vals = []
    for g, s in zip(gold_masks, soft_scores):
        prec, rec, _ = precision_recall_curve([int(v) for v in g], list(s))
        vals.append(auc(rec, prec))
    return sum(vals) / len(vals) if vals else float("nan")


def false_highlight_rate(pred_masks_on_normal: Iterable[Sequence[int]]) -> dict:
    """Share of gold-normal posts on which the model marks any token.

    HateXplain provides no rationale for normal posts, so standard
    plausibility metrics are undefined there. This rate measures how often a
    model nonetheless justifies a non-existent toxicity, together with the
    mean fraction of tokens marked.
    """
    masks = list(pred_masks_on_normal)
    if not masks:
        return {"rate": float("nan"), "mean_token_fraction": float("nan"), "n": 0}
    flagged = [sum(m) > 0 for m in masks]
    frac = [sum(m) / len(m) if len(m) else 0.0 for m in masks]
    return {"rate": sum(flagged) / len(masks), "mean_token_fraction": sum(frac) / len(masks), "n": len(masks)}


# Faithfulness -----------------------------------------------------------

def comprehensiveness(p_full: Sequence[dict], p_without: Sequence[dict], labels: Sequence[str]) -> list[float]:
    return [pf[y] - pw[y] for pf, pw, y in zip(p_full, p_without, labels)]


def sufficiency(p_full: Sequence[dict], p_only: Sequence[dict], labels: Sequence[str]) -> list[float]:
    return [pf[y] - po[y] for pf, po, y in zip(p_full, p_only, labels)]


def remove_tokens(tokens: Sequence[str], mask: Sequence[int]) -> list[str]:
    return [t for t, m in zip(tokens, mask) if not m]


def keep_tokens(tokens: Sequence[str], mask: Sequence[int]) -> list[str]:
    return [t for t, m in zip(tokens, mask) if m]


def topk_mask(scores: Sequence[float], k: int = 5) -> list[int]:
    """Binary mask of the k highest-scoring tokens (HateXplain uses k = 5)."""
    idx = sorted(range(len(scores)), key=lambda i: scores[i])[-k:] if k > 0 else []
    return [int(i in set(idx)) for i in range(len(scores))]


def random_mask_like(mask: Sequence[int], rng: random.Random) -> list[int]:
    """Random mask with the same number of marked tokens as ``mask``.

    Used as a control: a rationale is informative about faithfulness only to
    the extent that removing it changes the prediction more than removing an
    equally long random subset of tokens.
    """
    k = sum(mask)
    idx = set(rng.sample(range(len(mask)), k)) if k else set()
    return [int(i in idx) for i in range(len(mask))]


# Uncertainty ------------------------------------------------------------

def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile bootstrap confidence interval of a per-instance score."""
    vals = [v for v in values if not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return sum(vals) / n, lo, hi


def paired_bootstrap_diff(metric_fn, idx_a_inputs, idx_b_inputs, n: int, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over instances for the difference of a corpus metric.

    ``metric_fn(inputs, indices)`` computes the metric on a resample; the same
    resampled indices are applied to both systems, which accounts for the
    fact that both systems are evaluated on identical posts.
    """
    rng = random.Random(seed)
    base = metric_fn(idx_a_inputs, range(n)) - metric_fn(idx_b_inputs, range(n))
    diffs = []
    for _ in range(n_boot):
        ix = [rng.randrange(n) for _ in range(n)]
        diffs.append(metric_fn(idx_a_inputs, ix) - metric_fn(idx_b_inputs, ix))
    diffs.sort()
    p = sum(d <= 0 for d in diffs) / n_boot if base > 0 else sum(d >= 0 for d in diffs) / n_boot
    return {"diff": base, "ci_low": diffs[int(0.025 * n_boot)], "ci_high": diffs[int(0.975 * n_boot)],
            "p_one_sided": p}
