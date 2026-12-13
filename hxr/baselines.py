"""Encoder baselines: the released HateXplain BERT classifier.

The HateXplain authors released a three-class BERT model trained with
rationale supervision (``Hate-speech-CNERG/bert-base-uncased-hatexplain``;
the model card states that human rationales were included in training).
Running it on the same test posts as the LLMs gives a baseline whose
predictions, rationales and faithfulness scores are computed by exactly the
same evaluation code, which complements the numbers reported in the paper.

Label order. HateXplain encodes labels with ``LabelEncoder`` over
``Data/classes.npy`` = [hatespeech, normal, offensive]; the mapping below
uses that order when the model configuration carries only generic names.
The notebook verifies the mapping on the validation split before use.

Rationale. Following the attention-based explanations of the paper, the
token score is the attention from [CLS] to each word piece in the last
layer, averaged over heads; word-piece scores are aggregated to HateXplain
tokens by their maximum, and the top five tokens form the hard rationale
(``topk = 5`` in ``testing_with_rational.py``). The aggregation over word
pieces is a choice of this study and is not taken from the official code.
"""

from __future__ import annotations

HATEXPLAIN_BERT = "Hate-speech-CNERG/bert-base-uncased-hatexplain"
HATEXPLAIN_LABEL_ORDER = ["hatespeech", "normal", "offensive"]


def load_encoder(repo: str = HATEXPLAIN_BERT):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(repo)
    # Eager attention is requested because fused attention kernels do not
    # return attention weights.
    model = AutoModelForSequenceClassification.from_pretrained(repo, output_attentions=True,
                                                               attn_implementation="eager")
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    id2label = getattr(model.config, "id2label", {}) or {}
    names = [str(id2label.get(i, "")).lower().replace(" ", "") for i in range(model.config.num_labels)]
    if set(names) != {"hatespeech", "normal", "offensive"}:
        names = list(HATEXPLAIN_LABEL_ORDER)
    return model, tok, names


def encode_tokens(tok, words: list[str], max_length: int = 128):
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=max_length,
              return_tensors="pt")
    return enc, enc.word_ids(0)


def predict_with_attention(model, tok, label_names, posts_tokens: list[list[str]]):
    """Return per-post label distributions and token-level attention scores."""
    import torch

    dists, token_scores = [], []
    for words in posts_tokens:
        words = words or ["[UNK]"]
        enc, wid = encode_tokens(tok, words)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        probs = torch.softmax(out.logits[0].float(), -1).tolist()
        dists.append(dict(zip(label_names, probs)))
        att = out.attentions[-1][0].mean(0)[0]  # last layer, mean over heads, row of [CLS]
        scores = [0.0] * len(words)
        for j, w in enumerate(wid):
            if w is not None:
                scores[w] = max(scores[w], float(att[j]))
        token_scores.append(scores)
    return dists, token_scores


def label_distribution(model, tok, label_names, texts_tokens: list[list[str]]):
    import torch

    out = []
    for words in texts_tokens:
        enc, _ = encode_tokens(tok, words or ["[UNK]"])
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits[0].float()
        out.append(dict(zip(label_names, torch.softmax(logits, -1).tolist())))
    return out


def finetune_bert(train_posts, val_posts, model_name: str = "bert-base-uncased", epochs: int = 3,
                  lr: float = 2e-5, batch_size: int = 32, seed: int = 42, max_length: int = 128):
    """Fine-tune a plain BERT classifier without rationale supervision.

    This reproduces the *BERT* baseline of HateXplain in spirit (bert-base-uncased,
    three classes, no attention supervision) under the control of this study,
    which permits several seeds and an evaluation identical to that of the
    LLMs. Hyper-parameters are common defaults for BERT fine-tuning and are not
    taken from the HateXplain configuration files; the checkpoint with the best
    validation macro-F1 is kept.
    """
    import copy
    import random as _random

    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    from .metrics import classification_metrics

    _random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    names = list(HATEXPLAIN_LABEL_ORDER)
    lab2id = {l: i for i, l in enumerate(names)}
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, id2label=dict(enumerate(names)), label2id=lab2id, output_attentions=True,
        attn_implementation="eager")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)

    def collate(batch):
        enc = tok([p.tokens for p in batch], is_split_into_words=True, truncation=True,
                  max_length=max_length, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([lab2id[p.label] for p in batch])
        return enc

    train_posts = [p for p in train_posts if p.label in lab2id]
    loader = DataLoader(train_posts, batch_size=batch_size, shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    best, best_state, history = -1.0, None, []
    for ep in range(epochs):
        model.train()
        for batch in loader:
            batch = {k: v.to(dev) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        model.eval()
        dists = label_distribution(model, tok, names, [p.tokens for p in val_posts])
        m = classification_metrics([p.label for p in val_posts], [max(d, key=d.get) for d in dists])
        history.append({"epoch": ep + 1, "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"]})
        if m["macro_f1"] > best:
            best, best_state = m["macro_f1"], copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, tok, names, history
