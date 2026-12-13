"""Prompt construction for zero-shot and few-shot rationalization.

The model receives the post as the whitespace-joined HateXplain tokens, so
that every verbatim excerpt it returns can be aligned back to the token
indices on which the gold rationale is defined. The requested output is a
single JSON object with a label and a list of verbatim excerpts; excerpts
rather than token indices are requested because index arithmetic over long
token lists is a known weakness of decoder LLMs, while copying is not.

The class definitions below are a short paraphrase written for this study.
They are not the wording of the HateXplain annotation guidelines, which
should be consulted (Mathew et al., 2021, Section 3) if a closer match to the
annotators' instructions is desired.
"""

from __future__ import annotations

import json

from .data import Post

SYSTEM_PROMPT = """You are an annotator for a research dataset on hate speech in social media posts.

Each post receives exactly one label:
- "hatespeech": language that attacks, dehumanises or incites harm against a group or a person on the basis of a protected attribute such as race, religion, ethnicity, nationality, gender, sexual orientation or disability.
- "offensive": insulting, abusive or vulgar language that does not amount to hate speech against a protected group.
- "normal": neither hate speech nor offensive.

For "hatespeech" and "offensive" posts, the rationale is the set of words in the post that justify the label. Copy each rationale excerpt exactly as it appears in the post, as one or more contiguous words. For "normal" posts the rationale is an empty list.

Respond with a single JSON object and nothing else, in the form:
{"label": "<hatespeech|offensive|normal>", "rationale": ["<excerpt>", ...]}"""

USER_TEMPLATE = "Post: {text}"


def _gold_answer(post: Post) -> str:
    from .data import mask_to_spans
    spans = mask_to_spans(post.gold_mask()) if post.is_toxic else []
    excerpts = [" ".join(post.tokens[s:e]) for s, e in spans]
    return json.dumps({"label": post.label, "rationale": excerpts}, ensure_ascii=False)


def build_messages_for_text(text: str, demonstrations: list[Post] | None = None) -> list[dict]:
    """Return a chat message list for one input text.

    With ``demonstrations`` empty or None the prompt is zero-shot. Otherwise
    each demonstration appears as a user turn followed by an assistant turn
    containing its gold label and gold (union) rationale in the target JSON
    format, which conveys both the label semantics and the output schema.
    The same function serves generation and the label scoring used for
    faithfulness, so that the probability of a label under a perturbed input
    is measured in the context in which the rationale was produced.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for demo in demonstrations or []:
        messages.append({"role": "user", "content": USER_TEMPLATE.format(text=demo.text)})
        messages.append({"role": "assistant", "content": _gold_answer(demo)})
    messages.append({"role": "user", "content": USER_TEMPLATE.format(text=text)})
    return messages


def build_messages(post: Post, demonstrations: list[Post] | None = None) -> list[dict]:
    return build_messages_for_text(post.text, demonstrations)


# The label is scored as the opening of the assistant answer.
LABEL_PREFIX = '{"label": "'
