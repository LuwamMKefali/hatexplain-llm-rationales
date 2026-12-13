"""End-to-end procedures that produce and score prediction records.

Every system, whether a prompted LLM or an encoder, is reduced to the same
record per post, so that a single evaluation function scores all of them:

    post_id, system, setting, pred_label, pred_mask, soft_scores (optional),
    p_full, p_without, p_only, p_rand_without, p_rand_only, parse (LLMs only)

The four perturbed distributions are computed only for posts whose gold
label is toxic and whose predicted rationale is non-empty, as faithfulness
is undefined for an empty rationale. The share of posts that meet this
condition is reported as coverage.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from . import LABELS
from . import metrics as M
from .data import Aggregation, DEFAULT_AGGREGATION, Post
from .parsing import parse_output


# Record production ------------------------------------------------------

def run_llm(lm, posts: list[Post], setting: str, demonstrations=None, seed: int = 13,
            batch_size: int = 8, with_faithfulness: bool = True, out_path: str | Path | None = None,
            chunk_size: int = 64) -> list[dict]:
    """Generate, parse and (optionally) score faithfulness, chunk by chunk.

    With ``out_path`` set, each finished chunk is appended to a JSONL file and
    posts already present in that file are skipped, so that a run interrupted
    by a session time limit resumes where it stopped. The random control
    masks are seeded per post, which keeps them identical across resumptions.
    """
    from . import llm as L

    done = {}
    if out_path is not None and Path(out_path).exists():
        done = {r["post_id"]: r for r in load_records(out_path)}
    todo = [p for p in posts if p.post_id not in done]
    for start in range(0, len(todo), chunk_size):
        chunk = todo[start:start + chunk_size]
        raw = L.generate(lm, [p.text for p in chunk], demonstrations, batch_size=batch_size)
        records = []
        for p, out in zip(chunk, raw):
            parsed = parse_output(out, p.tokens)
            records.append({"post_id": p.post_id, "system": lm.name, "setting": setting,
                            "raw_output": out, "pred_label": parsed.label, "pred_mask": parsed.mask,
                            "pred_mask_strict": parsed.mask_strict,
                            "parse": {k: v for k, v in asdict(parsed).items() if k not in ("mask", "mask_strict")}})
        if with_faithfulness:
            _add_faithfulness(records, chunk,
                              lambda texts: L.label_distribution(lm, texts, demonstrations, batch_size=batch_size),
                              as_text=True, seed=seed)
        if out_path is not None:
            append_records(records, out_path)
        for r in records:
            done[r["post_id"]] = r
        print(f"{setting}: {len(done)}/{len(posts)} posts", flush=True)
    return [done[p.post_id] for p in posts if p.post_id in done]


def run_encoder(model, tok, label_names, posts: list[Post], system: str, k: int = 5,
                seed: int = 13) -> list[dict]:
    from . import baselines as B

    dists, scores = B.predict_with_attention(model, tok, label_names, [p.tokens for p in posts])
    records = []
    for p, d, s in zip(posts, dists, scores):
        pred = max(d, key=d.get)
        records.append({"post_id": p.post_id, "system": system, "setting": f"attention_top{k}",
                        "pred_label": pred, "pred_mask": M.topk_mask(s, k), "soft_scores": s,
                        "p_full": d})
    _add_faithfulness(records, posts, lambda toks: B.label_distribution(model, tok, label_names, toks),
                      as_text=False, seed=seed, have_full=True)
    return records


def _add_faithfulness(records, posts, scorer, as_text: bool, seed: int, have_full: bool = False):
    by_id = {p.post_id: p for p in posts}
    idx = [i for i, r in enumerate(records)
           if by_id[r["post_id"]].is_toxic and r["pred_label"] in LABELS and sum(r["pred_mask"]) > 0]
    variants = {"p_full": [], "p_without": [], "p_only": [], "p_rand_without": [], "p_rand_only": []}
    for i in idx:
        toks, m = by_id[records[i]["post_id"]].tokens, records[i]["pred_mask"]
        rm = M.random_mask_like(m, random.Random(f"{seed}-{records[i]['post_id']}"))
        variants["p_full"].append(toks)
        variants["p_without"].append(M.remove_tokens(toks, m))
        variants["p_only"].append(M.keep_tokens(toks, m))
        variants["p_rand_without"].append(M.remove_tokens(toks, rm))
        variants["p_rand_only"].append(M.keep_tokens(toks, rm))
    for key, inputs in variants.items():
        if key == "p_full" and have_full:
            continue
        dists = scorer([" ".join(t) for t in inputs] if as_text else inputs) if inputs else []
        for i, d in zip(idx, dists):
            records[i][key] = d


def save_records(records: list[dict], path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_records(records: list[dict], path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_records(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# Evaluation -------------------------------------------------------------

def evaluate(records: list[dict], posts: list[Post], aggregation: Aggregation = DEFAULT_AGGREGATION,
             n_boot: int = 1000) -> dict:
    """Score one system on the posts it was run on."""
    by_id = {p.post_id: p for p in posts}
    recs = [r for r in records if r["post_id"] in by_id]
    gold = [by_id[r["post_id"]].label for r in recs]
    pred = [r["pred_label"] for r in recs]
    out = {"n": len(recs), "classification": M.classification_metrics(gold, pred),
           "confusion": M.confusion_matrix(gold, pred)}

    tox = [r for r in recs if by_id[r["post_id"]].is_toxic]
    g_masks = [by_id[r["post_id"]].gold_mask(aggregation) for r in tox]
    p_masks = [r["pred_mask"] for r in tox]
    out["plausibility"] = {"token": M.token_prf(g_masks, p_masks), "iou": M.iou_f1(g_masks, p_masks),
                           "iou_per_token_spans": M.iou_f1(g_masks, p_masks, merge_pred=False),
                           "n_toxic": len(tox)}
    if tox and all("pred_mask_strict" in r for r in tox):
        ps = [r["pred_mask_strict"] for r in tox]
        out["plausibility"]["token_strict"] = M.token_prf(g_masks, ps)
        out["plausibility"]["iou_strict"] = M.iou_f1(g_masks, ps)
    if tox and all("soft_scores" in r for r in tox):
        keep = [(g, r["soft_scores"]) for g, r in zip(g_masks, tox) if 0 < sum(g) < len(g)]
        out["plausibility"]["auprc"] = M.auprc([k[0] for k in keep], [k[1] for k in keep])
    lens = [sum(m) / len(m) for m in p_masks if len(m)]
    out["rationale_length"] = {"mean_tokens": mean(sum(m) for m in p_masks) if p_masks else float("nan"),
                               "mean_fraction": mean(lens) if lens else float("nan"),
                               "gold_mean_tokens": mean(sum(m) for m in g_masks) if g_masks else float("nan")}
    normal = [r["pred_mask"] for r in recs if by_id[r["post_id"]].label == "normal"]
    out["false_highlight_normal"] = M.false_highlight_rate(normal)

    f = [r for r in tox if "p_without" in r]
    out["faithfulness"] = {"coverage": len(f) / len(tox) if tox else float("nan"), "n": len(f)}
    if f:
        y = [r["pred_label"] for r in f]
        pf = [r["p_full"] for r in f]
        comp = M.comprehensiveness(pf, [r["p_without"] for r in f], y)
        suff = M.sufficiency(pf, [r["p_only"] for r in f], y)
        rcomp = M.comprehensiveness(pf, [r["p_rand_without"] for r in f], y)
        rsuff = M.sufficiency(pf, [r["p_rand_only"] for r in f], y)
        for name, vals in [("comprehensiveness", comp), ("sufficiency", suff),
                           ("random_comprehensiveness", rcomp), ("random_sufficiency", rsuff),
                           ("comprehensiveness_minus_random", [a - b for a, b in zip(comp, rcomp)]),
                           ("sufficiency_minus_random", [a - b for a, b in zip(suff, rsuff)])]:
            m_, lo, hi = M.bootstrap_ci(vals, n_boot=n_boot)
            out["faithfulness"][name] = {"mean": m_, "ci95": [lo, hi]}
    if recs and "parse" in recs[0]:
        ps = [r["parse"] for r in recs]
        n_ex = sum(p["n_exact"] + p["n_normalised"] + p["n_inexact"] + p["n_unaligned"] for p in ps)
        out["format"] = {
            "json_ok_rate": mean(p["json_ok"] for p in ps),
            "label_ok_rate": mean(p["label_ok"] for p in ps),
            "excerpt_exact_share": sum(p["n_exact"] for p in ps) / n_ex if n_ex else float("nan"),
            "excerpt_normalised_share": sum(p["n_normalised"] for p in ps) / n_ex if n_ex else float("nan"),
            "excerpt_inexact_share": sum(p["n_inexact"] for p in ps) / n_ex if n_ex else float("nan"),
            "excerpt_unaligned_share": sum(p["n_unaligned"] for p in ps) / n_ex if n_ex else float("nan"),
        }
    return out


def per_instance_table(records: list[dict], posts: list[Post], aggregation: Aggregation = DEFAULT_AGGREGATION):
    """One row per post with its scores, used for qualitative error analysis."""
    import pandas as pd

    by_id = {p.post_id: p for p in posts}
    rows = []
    for r in records:
        p = by_id.get(r["post_id"])
        if p is None:
            continue
        g = p.gold_mask(aggregation)
        tok = M.token_prf([g], [r["pred_mask"]]) if p.is_toxic else None
        y = r["pred_label"]
        rows.append({
            "post_id": p.post_id, "system": r["system"], "setting": r["setting"], "gold": p.label,
            "pred": y, "correct": y == p.label, "agreement": p.agreement, "n_tokens": len(p.tokens),
            "gold_len": sum(g), "pred_len": sum(r["pred_mask"]),
            "token_f1": tok["f1"] if tok and tok["n"] else None,
            "comp": (r["p_full"][y] - r["p_without"][y]) if "p_without" in r else None,
            "suff": (r["p_full"][y] - r["p_only"][y]) if "p_only" in r else None,
            "errors": ";".join(r.get("parse", {}).get("errors", [])),
            "text": p.text,
            "gold_rationale": " | ".join(" ".join(p.tokens[s:e]) for s, e in _spans(g)),
            "pred_rationale": " | ".join(" ".join(p.tokens[s:e]) for s, e in _spans(r["pred_mask"])),
        })
    return pd.DataFrame(rows)


def _spans(mask):
    from .data import mask_to_spans
    return mask_to_spans(mask)
