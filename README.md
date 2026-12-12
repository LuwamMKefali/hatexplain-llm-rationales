# Evaluating LLM-Based Rationalization for Hate Speech Classification

This repository contains the code, notebooks and evaluation protocol of a study on extractive rationales produced by prompted open-weight large language models (LLMs). The study uses HateXplain (Mathew et al., 2021), a benchmark in which every post carries a three-way label (hate speech, offensive, normal) and token-level human rationales. Each model is asked to label a post and to quote the words that justify the label. The rationales are evaluated for **plausibility**, meaning agreement with human rationales, and for **faithfulness**, meaning the dependence of the prediction on the rationale. Both follow the metric definitions of the ERASER benchmark (DeYoung et al., 2020). The prompted LLMs are compared with encoder-based baselines on the official HateXplain test split.

> **Content warning.** HateXplain consists of real social media posts that contain slurs and hateful language. Notebooks 02 and 05 print such posts verbatim for parsing checks and error analysis.

## Research questions

1. **Classification.** How do zero-shot and few-shot prompted LLMs compare with encoder baselines (BERT, BERT-HateXplain) in accuracy and macro-F1 on the HateXplain test split?
2. **Plausibility.** To what extent do the rationales extracted by LLMs agree with human rationales? How does this agreement compare with attention-based encoder rationales, simple reference systems and the agreement among annotators?
3. **Faithfulness.** Does removing an LLM's rationale lower the probability of its prediction more than removing a random rationale of the same length, and does the rationale alone suffice to preserve the prediction?
4. **Prompting regime.** How do few-shot demonstrations change classification, rationale length, plausibility and faithfulness compared with zero-shot prompting?

## Models

| Role | Model | Access |
|---|---|---|
| Prompted LLM | `Qwen/Qwen2.5-7B-Instruct` | open |
| Prompted LLM | `meta-llama/Llama-3.1-8B-Instruct` | gated on Hugging Face (access request required) |
| Encoder baseline | `Hate-speech-CNERG/bert-base-uncased-hatexplain`, released by the HateXplain authors | open |
| Encoder baseline | `bert-base-uncased` fine-tuned on the training split without rationale supervision, 3 seeds | trained in notebook 04 |
| Reported baselines | BERT and BERT-HateXplain, Table 6 of Mathew et al. (2021) | quoted from the paper |

The LLMs are used through prompting only. No LLM is fine-tuned.

## Repository structure

```
hxr/                      shared package used by all notebooks
  data.py                 loading, majority labels, rationale aggregation, pilot and demonstration sampling
  prompts.py              zero-shot and few-shot chat prompts, JSON output schema
  parsing.py              JSON extraction, label normalisation, alignment of excerpts to tokens
  metrics.py              accuracy, macro-F1, token F1, IOU F1, AUPRC, comprehensiveness, sufficiency, bootstrap
  llm.py                  generation and label-likelihood scoring for causal LMs
  baselines.py            HateXplain BERT checkpoint, attention rationales, BERT fine-tuning
  reference.py            model-free reference systems and annotator agreement
  pipeline.py             production and evaluation of per-post prediction records
  plots.py                figure style
notebooks/
  01_data_and_gold_rationales.ipynb   dataset properties and choice of gold rationale (CPU)
  02_pilot_validation.ipynb           pilot subset, demonstrations, parser checks, reference systems (CPU)
  03_llm_inference_kaggle.ipynb       LLM generation and faithfulness scoring (Kaggle, GPU T4 x2)
  04_encoder_baselines_kaggle.ipynb   released checkpoint and fine-tuned BERT (Kaggle, GPU)
  05_evaluation_and_analysis.ipynb    scores, comparison, figures, error analysis (CPU)
tests/                    agreement with the ERASER reference implementation; end-to-end runs with tiny models
data/                     HateXplain files, pilot ids, demonstration ids
results/                  prediction records (JSONL), one file per system and setting
figures/                  figures written by the notebooks
```

## Data

The HateXplain files (`dataset.json`, `post_id_divisions.json`) come from the official repository, [hate-alert/HateXplain](https://github.com/hate-alert/HateXplain), which is distributed under the MIT License. The notebooks download them automatically if they are missing. The official train, validation and test split is used without modification.

## Running the experiments

### Local, CPU only

```bash
pip install -r requirements.txt pytest
jupyter nbconvert --to notebook --execute notebooks/01_data_and_gold_rationales.ipynb
jupyter nbconvert --to notebook --execute notebooks/02_pilot_validation.ipynb
```

Tests: the metric tests compare this implementation with the ERASER code shipped in the HateXplain repository.

```bash
git clone --depth 1 https://github.com/hate-alert/HateXplain /tmp/HateXplain
ERASER_PATH=/tmp/HateXplain/eraserbenchmark python -m pytest tests -q
```

### Kaggle, GPU

1. **Code.** Upload the repository (or a zip of `hxr/`, `data/`, `notebooks/`, `results/`) as a private Kaggle Dataset and attach it to each notebook. The notebooks locate the `hxr` package under `/kaggle/input`.
2. **Hugging Face token.** Create a token of type *Read* at huggingface.co/settings/tokens, using an account that has been granted access to Llama 3.1. In the Kaggle notebook editor, open *Add-ons*, then *Secrets*, and add a secret with the label `HF_TOKEN`. Attach it to the notebook. The code reads it with `kaggle_secrets.UserSecretsClient().get_secret("HF_TOKEN")` and passes it only to `from_pretrained`. Never commit a token to the repository.
3. **Settings.** Use accelerator *GPU T4 x2*, with internet enabled.
4. **Order.** Run notebook 03 once per model (`MODEL = "qwen2.5-7b"`, then `"llama-3.1-8b"`), then notebook 04, then notebook 05 with the outputs of 03 and 04 attached. Notebook 03 first runs a 100-post pilot on the validation split and reports format statistics. Its full run appends results after every chunk of posts, so an interrupted session can resume.

Each LLM is loaded in float16 and distributed across both T4 GPUs (`device_map="auto"`), so no quantization is involved. Decoding is greedy.

## Experimental design

**Gold labels.** The gold label is the majority of three annotators. Posts on which all three annotators disagree are excluded, as in the official code. The official test split has 1,924 posts and none of them is excluded.

**Gold rationales.** The primary reference is the union of the annotators' rationale masks. This is the rule in the official evaluation notebook of HateXplain, so it keeps the comparison with the published baselines valid. A majority rule (a token is marked by at least two annotators) is reported as a robustness check. The two rules differ substantially in length (notebook 01).

**Scope of rationale metrics.** Normal posts carry no human rationales. Plausibility and faithfulness are therefore computed on the toxic test posts only, as in the official evaluation. On normal posts, a *false highlight rate* records how often a model marks tokens anyway.

**LLM output.** Each model returns `{"label": ..., "rationale": [verbatim excerpts]}`. Excerpts are aligned to the HateXplain tokens. A *strict* score uses only excerpts found verbatim. A *lenient* score adds a token-level fallback for non-verbatim excerpts. Malformed output is counted as a format failure and is never repaired into a prediction.

**Few-shot demonstrations.** Six demonstrations are drawn from the training split, two per class, with a fixed seed. Only unanimously labelled posts of 8 to 40 tokens are eligible. Toxic demonstrations show their union rationale.

**Faithfulness for LLMs.** The probability of each label is obtained by scoring the answer prefix `{"label": "<label>"` as a continuation of the same prompt and renormalising over the three labels. Comprehensiveness is p(y | x) − p(y | x without r), and sufficiency is p(y | x) − p(y | r only), where y is the label the model generated. Each score is compared with a random rationale of the same length on the same post.

**Encoder rationales.** The rationale is the top 5 tokens by last-layer [CLS] attention, matching the top-k setting of the HateXplain code.

**IOU F1 conventions.** The published HateXplain values treat each of the top-k tokens as a separate one-token span. That convention is reported for comparability, together with a variant that merges contiguous tokens into spans.

**Uncertainty.** All scores come with 95% bootstrap confidence intervals over posts. Differences in macro-F1 between an LLM and the released encoder are tested with a paired bootstrap.

**Reference points.** Random rationales (top 5, and union length), a frequency lexicon fitted on training rationales, and leave-one-annotator-out agreement place the model scores between a chance level and a human level.

## Results

*To be added after the GPU runs.* The main tables (`scoreboard_union.csv`, `scoreboard_majority.csv`, `comparison_with_reported.csv`) and figures are produced by notebook 05.

## Limitations

- Published encoder scores index BERT word pieces, whereas this study indexes HateXplain word tokens for every system. Recomputed and published encoder scores are therefore close but not identical quantities.
- The class definitions in the prompt are a short paraphrase written for this study, not the original HateXplain annotation guidelines.
- Results refer to two 7 to 8B instruction-tuned models under greedy decoding and one prompt template. Sensitivity to the prompt wording is not exhaustively explored.

## Citation of the resources used

```bibtex
@inproceedings{mathew2021hatexplain,
  title     = {HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection},
  author    = {Mathew, Binny and Saha, Punyajoy and Yimam, Seid Muhie and Biemann, Chris and Goyal, Pawan and Mukherjee, Animesh},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {35},
  number    = {17},
  year      = {2021},
  doi       = {10.1609/aaai.v35i17.17745}
}

@inproceedings{deyoung2020eraser,
  title     = {{ERASER}: A Benchmark to Evaluate Rationalized {NLP} Models},
  author    = {DeYoung, Jay and Jain, Sarthak and Rajani, Nazneen Fatema and Lehman, Eric and Xiong, Caiming and Socher, Richard and Wallace, Byron C.},
  booktitle = {Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics},
  year      = {2020},
  url       = {https://aclanthology.org/2020.acl-main.408/}
}
```

## Context

This is a project work for course 91258, Natural Language Processing, at the University of Bologna.

## License

The code in this repository is released under the MIT License (see `LICENSE`). HateXplain data remain under the license of their original repository.
