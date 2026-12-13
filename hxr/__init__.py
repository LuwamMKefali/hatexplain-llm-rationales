"""Evaluation of LLM-based rationalization on HateXplain.

The package collects the components of the study: data loading and gold
aggregation (``data``), prompt construction (``prompts``), parsing of model
output and alignment of extracted spans to post tokens (``parsing``),
plausibility, faithfulness and classification metrics (``metrics``), model
runners for prompted LLMs (``llm``) and encoder baselines (``baselines``), and
figure helpers (``plots``).
"""

LABELS = ("hatespeech", "offensive", "normal")
TOXIC_LABELS = ("hatespeech", "offensive")
