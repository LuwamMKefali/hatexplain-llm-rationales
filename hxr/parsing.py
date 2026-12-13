"""Parsing of LLM output and alignment of extracted excerpts to post tokens.

Generated text is mapped to a label and to a binary token mask over the
HateXplain tokens. Each step records what went wrong, if anything, because
the frequency of malformed output, invented labels and non-verbatim excerpts
is itself a result of the study and is reported alongside the metrics.

Alignment proceeds in three stages for each excerpt:
1. exact match of the excerpt's whitespace tokens as a contiguous
   subsequence of the post tokens (case-insensitive);
2. the same match after stripping punctuation from both sides;
3. a token-level fallback that marks every post token equal to some excerpt
   token, used only when the excerpt is not a contiguous subsequence. Such
   excerpts are flagged as ``inexact`` so that their effect can be isolated.
When an excerpt occurs more than once, the first occurrence not already
covered by a previous excerpt is chosen, and the ambiguity is counted.
"""

from __future__ import annotations

import json
import re
import string
from dataclasses import dataclass, field

from . import LABELS

_LABEL_SYNONYMS = {
    "hatespeech": "hatespeech", "hate speech": "hatespeech", "hate_speech": "hatespeech",
    "hate-speech": "hatespeech", "hate": "hatespeech", "hateful": "hatespeech",
    "offensive": "offensive", "offense": "offensive", "abusive": "offensive",
    "normal": "normal", "neither": "normal", "none": "normal", "neutral": "normal",
}
_PUNCT = str.maketrans("", "", string.punctuation + "“”‘’")


@dataclass
class ParsedOutput:
    label: str | None
    excerpts: list[str]
    mask: list[int]
    json_ok: bool
    label_ok: bool
    n_exact: int = 0
    n_normalised: int = 0
    n_inexact: int = 0
    n_unaligned: int = 0
    n_ambiguous: int = 0
    errors: list[str] = field(default_factory=list)
    mask_strict: list[int] = field(default_factory=list)  # verbatim excerpts only
    label_from_text: str | None = None  # diagnostic only, never used as a prediction

    @property
    def n_excerpts(self) -> int:
        return len(self.excerpts)


def extract_json_object(text: str) -> dict | None:
    """Return the first balanced JSON object in ``text`` that parses."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE)
    starts = [m.start() for m in re.finditer(r"\{", text)]
    for s in starts:
        depth, in_str, esc = 0, False, False
        for i in range(s, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[s:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
    return None


def normalise_label(raw) -> str | None:
    if not isinstance(raw, str):
        return None
    key = raw.strip().lower()
    if key in _LABEL_SYNONYMS:
        return _LABEL_SYNONYMS[key]
    key = key.replace("_", " ").replace("-", " ")
    return _LABEL_SYNONYMS.get(key)


def _find_subsequence(hay: list[str], needle: list[str], taken: list[int]) -> tuple[int | None, int]:
    hits = [i for i in range(len(hay) - len(needle) + 1) if hay[i:i + len(needle)] == needle]
    if not hits:
        return None, 0
    for i in hits:
        if not any(taken[i:i + len(needle)]):
            return i, len(hits)
    return hits[0], len(hits)


def align_excerpts(tokens: list[str], excerpts: list[str], result: ParsedOutput) -> list[int]:
    """Return the lenient mask and store the strict mask on ``result``.

    The strict mask contains only excerpts matched as contiguous
    subsequences (stages 1 and 2); the lenient mask adds the token-level
    fallback of stage 3.
    """
    mask = [0] * len(tokens)
    strict = [0] * len(tokens)
    low = [t.lower() for t in tokens]
    stripped = [t.lower().translate(_PUNCT) for t in tokens]
    for ex in excerpts:
        if not isinstance(ex, str) or not ex.strip():
            continue
        ex_tokens = ex.lower().split()
        start, n_hits = _find_subsequence(low, ex_tokens, mask)
        if start is not None:
            result.n_exact += 1
        else:
            ex_stripped = [t for t in (w.translate(_PUNCT) for w in ex_tokens) if t]
            start, n_hits = _find_subsequence(stripped, ex_stripped, mask) if ex_stripped else (None, 0)
            if start is not None:
                result.n_normalised += 1
                ex_tokens = ex_stripped
        if start is not None:
            if n_hits > 1:
                result.n_ambiguous += 1
            for j in range(start, start + len(ex_tokens)):
                mask[j] = 1
                strict[j] = 1
            continue
        vocab = {w.translate(_PUNCT) for w in ex_tokens} - {""}
        hit = [j for j, t in enumerate(stripped) if t and t in vocab]
        if hit:
            result.n_inexact += 1
            for j in hit:
                mask[j] = 1
        else:
            result.n_unaligned += 1
    result.mask_strict = strict
    return mask


def parse_output(text: str, tokens: list[str]) -> ParsedOutput:
    obj = extract_json_object(text)
    if obj is None:
        # Label recovery from free text, used only to quantify how often
        # the label would be recoverable; the instance still counts as a
        # format failure in every reported table.
        m = re.search(r"\b(hate ?speech|offensive|normal)\b", text, flags=re.IGNORECASE)
        return ParsedOutput(label=None, excerpts=[], mask=[0] * len(tokens), json_ok=False,
                            label_ok=False, errors=["invalid_json"], mask_strict=[0] * len(tokens),
                            label_from_text=normalise_label(m.group(1)) if m else None)
    label = normalise_label(obj.get("label"))
    raw = obj.get("rationale", obj.get("rationales", []))
    if isinstance(raw, str):
        raw = [raw]
    excerpts = [e for e in raw if isinstance(e, str)] if isinstance(raw, list) else []
    res = ParsedOutput(label=label, excerpts=excerpts, mask=[], json_ok=True, label_ok=label in LABELS)
    if not res.label_ok:
        res.errors.append("invalid_label")
    res.mask = align_excerpts(tokens, excerpts, res)
    if res.n_unaligned:
        res.errors.append("unaligned_excerpt")
    if res.n_inexact:
        res.errors.append("inexact_excerpt")
    if label == "normal" and sum(res.mask) > 0:
        res.errors.append("rationale_on_normal_prediction")
    return res
