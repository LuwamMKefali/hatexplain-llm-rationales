"""Prompted LLM runner: generation and label-likelihood scoring.

The runner requires ``torch``, ``transformers`` and ``accelerate``; it is
intended for a Kaggle runtime with two T4 GPUs (2 x 16 GB). A 7 to 8 billion
parameter model in float16 occupies roughly 15 to 16 GB, more than one T4
holds, so ``device_map="auto"`` places its layers across both GPUs. Models
are therefore evaluated without quantization; 4-bit loading through
``bitsandbytes`` remains available for single-GPU runtimes. Decoding is
greedy, so that each prediction is a deterministic function of model, prompt
and input.

Faithfulness requires p(y | input) for a fixed label y under modified inputs.
A generated answer gives no such probability, so the label is instead scored
as a continuation of the assistant turn: the prompt is rendered with the
model's chat template, followed by the answer prefix ``{"label": "`` and each
candidate label with its closing quote. The summed token log-probability of
each continuation is converted into a distribution over the three labels by
a softmax. The closing quote is included so that a label is not credited for
being a prefix of a longer string. This yields a proper conditional
distribution over the label set without altering the prompt under which the
rationale was produced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import LABELS
from .prompts import LABEL_PREFIX, build_messages_for_text

MODEL_REGISTRY = {
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
}


@dataclass
class LoadedModel:
    name: str
    model: object
    tokenizer: object


def load_model(name: str, four_bit: bool = False, token: str | None = None) -> LoadedModel:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    repo = MODEL_REGISTRY.get(name, name)
    tok = AutoTokenizer.from_pretrained(repo, token=token)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"device_map": "auto", "torch_dtype": torch.float16, "token": token}
    if four_bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(repo, **kwargs)
    model.eval()
    return LoadedModel(name=repo, model=model, tokenizer=tok)


def _render(lm: LoadedModel, messages: list[dict]) -> str:
    return lm.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate(lm: LoadedModel, texts: list[str], demonstrations=None,
             batch_size: int = 8, max_new_tokens: int = 200) -> list[str]:
    import torch

    prompts = [_render(lm, build_messages_for_text(t, demonstrations)) for t in texts]
    outputs = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i:i + batch_size]
        enc = lm.tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(lm.model.device)
        with torch.no_grad():
            gen = lm.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                    temperature=None, top_p=None, top_k=None,
                                    pad_token_id=lm.tokenizer.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        outputs.extend(lm.tokenizer.batch_decode(new, skip_special_tokens=True))
    return outputs


def label_distribution(lm: LoadedModel, texts: list[str], demonstrations=None,
                       batch_size: int = 6) -> list[dict]:
    """Return p(label | text) over the three labels for each text.

    Each text produces three sequences (one per label) that share a prompt;
    only the log-probabilities of the label continuation are summed.
    """
    import torch

    seqs, cont_lens = [], []
    for t in texts:
        prompt = _render(lm, build_messages_for_text(t, demonstrations)) + LABEL_PREFIX
        p_ids = lm.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        for lab in LABELS:
            full = lm.tokenizer(prompt + lab + '"', add_special_tokens=False)["input_ids"]
            # The continuation is identified by the shared prefix length,
            # which is robust to tokenisers that merge across the boundary.
            k = 0
            while k < min(len(p_ids), len(full)) and p_ids[k] == full[k]:
                k += 1
            seqs.append(full)
            cont_lens.append(len(full) - k)
    scores = []
    pad = lm.tokenizer.pad_token_id
    for i in range(0, len(seqs), batch_size * len(LABELS)):
        chunk = seqs[i:i + batch_size * len(LABELS)]
        lens = cont_lens[i:i + batch_size * len(LABELS)]
        L = max(len(s) for s in chunk)
        ids = torch.full((len(chunk), L), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, s in enumerate(chunk):  # left padding
            ids[j, L - len(s):] = torch.tensor(s)
            att[j, L - len(s):] = 1
        ids, att = ids.to(lm.model.device), att.to(lm.model.device)
        # Positions are counted from the first non-padding token, as in
        # generate(), so that a sequence is scored identically whatever the
        # length of the other sequences in its batch.
        pos = (att.cumsum(-1) - 1).clamp(min=0)
        # Only the last K positions, which predict the label continuation,
        # are projected onto the vocabulary. Projecting every position would
        # materialise a (sequences x length x vocabulary) tensor, several GB
        # for few-shot prompts with a 150k-token vocabulary.
        K = max(lens)
        with torch.no_grad():
            hidden = lm.model.get_decoder()(input_ids=ids, attention_mask=att, position_ids=pos).last_hidden_state
            head = lm.model.get_output_embeddings()
            logits = head(hidden[:, L - K - 1:L - 1].to(head.weight.device)).float()
        logp = torch.log_softmax(logits, dim=-1)
        tgt = ids[:, L - K:].to(logp.device)
        tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        for j, c in enumerate(lens):
            scores.append(tok_lp[j, K - c:].sum().item() if c > 0 else float("-inf"))
        del hidden, logits, logp
    out = []
    for i in range(0, len(scores), len(LABELS)):
        s = scores[i:i + len(LABELS)]
        m = max(s)
        z = sum(math.exp(v - m) for v in s)
        out.append({lab: math.exp(v - m) / z for lab, v in zip(LABELS, s)})
    return out
