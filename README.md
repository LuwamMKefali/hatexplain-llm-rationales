# Evaluating LLM-based rationalization on HateXplain

Code and notebooks for the project work of course 91258 (Natural Language Processing, University of Bologna). The study measures how well prompted open-weight LLMs classify HateXplain posts and justify their labels with extracted rationales. Classification, plausibility and faithfulness are compared with encoder baselines on the official test split.

## Contents

| Path | Role | Where it runs |
|---|---|---|
| `hxr/` | Shared package: data and gold aggregation, prompts, parsing, metrics, model runners, figures | everywhere |
| `notebooks/01_data_and_gold_rationales.ipynb` | Dataset properties, choice of gold rationale, human agreement | CPU (executed) |
| `notebooks/02_pilot_validation.ipynb` | Pilot subset, few-shot demonstrations, parser round-trip, model-free reference systems | CPU (executed) |
| `notebooks/03_llm_inference_kaggle.ipynb` | Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, zero-shot and few-shot, with faithfulness scoring | Kaggle, GPU T4 x2 |
| `notebooks/04_encoder_baselines_kaggle.ipynb` | Released HateXplain BERT checkpoint and plain BERT (3 seeds) on the same test posts | Kaggle, GPU |
| `notebooks/05_evaluation_and_analysis.ipynb` | All scores, comparison with reported baselines, figures, error analysis | CPU |
| `tests/` | Metric agreement with the original ERASER code; end-to-end runs with tiny local models | CPU |
| `data/` | HateXplain `dataset.json` and `post_id_divisions.json` (from github.com/hate-alert/HateXplain), pilot ids, demonstration ids | |
| `results/`, `figures/` | Prediction files (JSONL) and figures | |

Notebooks 03 to 05 are delivered without outputs, because the model runs have not been executed yet.

## Order of execution

1. Notebooks 01 and 02 have already been executed. They fix `data/pilot_ids.json` and `data/demonstrations.json`, which the later runs read.
2. Notebook 03, run once with `MODEL = "qwen2.5-7b"` and once with `MODEL = "llama-3.1-8b"`. Each run first executes a 100-post pilot on the validation split and prints format statistics. Check those before relying on the full run.
3. Notebook 04.
4. Notebook 05, with the output versions of notebooks 03 and 04 attached as inputs.

## Setup on Kaggle

### 1. Upload the code as a Kaggle Dataset

1. On kaggle.com, open *Datasets* and choose *New Dataset*.
2. Upload `hatexplain_rationalization_kaggle.zip` from the project files. Kaggle unpacks it, keeping the folders `hxr/`, `data/` and `notebooks/`.
3. Name the dataset (for example `hxr-code`) and keep it private. The notebooks search `/kaggle/input` for the `hxr` folder, so the name doesn't matter.
4. After any change to the code, use *New Version* on the dataset so the notebooks pick up the change.

### 2. Create a Hugging Face access token

1. Sign in at huggingface.co with the account that was granted access to `meta-llama/Llama-3.1-8B-Instruct`. That model page should say that access has been granted.
2. Open *Settings* and then *Access Tokens* (huggingface.co/settings/tokens), and choose *Create new token*.
3. Choose the token type **Read**. A read token is enough to download gated models, and it can't change anything on the account.
4. Name the token (for example `kaggle-hatexplain`), create it, and copy it right away. The full value is shown only once.
5. Treat the token like a password. Don't paste it into a notebook cell, a file or a message. If it is ever exposed, revoke it on the same page and create a new one.

### 3. Store the token as a Kaggle Secret

1. Open notebook 03 in Kaggle: *Code*, then *New Notebook*, then *File* and *Import Notebook*, and upload `03_llm_inference_kaggle.ipynb`.
2. In the notebook editor, open the *Add-ons* menu and choose *Secrets*.
3. Choose *Add a new secret*. Set the **label** to `HF_TOKEN` exactly as written, because the code reads this name. Paste the token as the **value**.
4. Tick the checkbox next to `HF_TOKEN` so the secret is attached to this notebook. A secret is attached per notebook, so repeat this step for any copy of the notebook.

The code reads the secret in the model-loading cell:

```python
from kaggle_secrets import UserSecretsClient
token = UserSecretsClient().get_secret("HF_TOKEN")
lm = load_model(MODEL, four_bit=False, token=token)   # passed to from_pretrained
```

The token is passed only to `from_pretrained`. It is never printed or written to the output files.

### 4. Notebook settings

In the notebook's right-hand panel (*Settings*):

- **Accelerator**: GPU T4 x2.
- **Internet**: on. This needs a phone-verified Kaggle account. It is required for downloading the models and the HateXplain files.
- **Input**: *Add Input*, then the `hxr-code` dataset.

Then use *Save Version* with *Save & Run All (Commit)*. The run continues after the browser is closed, and the files in `/kaggle/working/results` are kept as the version's output. If a session stops before the end, rerunning the notebook resumes from the saved JSONL files, provided they are available. To make them available, attach the previous version's output as an input and copy it to `/kaggle/working/results` first.

### 5. Hardware notes

Each model is loaded in float16 and its layers are distributed over both T4 GPUs (`device_map="auto"`). A 7 to 8B model in float16 needs roughly 15 to 16 GB, so it does not fit on a single 16 GB T4. On a single-GPU runtime, `load_model(..., four_bit=True)` loads the model in 4-bit NF4 instead. That changes the model's numerics, so it should be reported if used. Kaggle's GPU quota and session limits change from time to time. Check the current values on the Kaggle settings page rather than relying on any figure written here.

## Local tests

```bash
pip install -r requirements.txt pytest
git clone --depth 1 https://github.com/hate-alert/HateXplain /tmp/HateXplain
ERASER_PATH=/tmp/HateXplain/eraserbenchmark python -m pytest tests -q
```

## Main design choices (details in the notebooks)

- **Gold label**: majority of three annotators. The official test split has 1,924 posts and none is undecided.
- **Gold rationale**: the union of annotator masks, as in the official evaluation notebook. The majority rule (at least two annotators) is reported as a robustness check.
- **Scope of rationale metrics**: plausibility and faithfulness are computed on the 1,142 toxic test posts only, as in the official evaluation. On normal posts, the false highlight rate measures how often a model marks tokens anyway.
- **LLM output**: JSON `{"label": ..., "rationale": [verbatim excerpts]}`, aligned to the HateXplain tokens. A strict score uses only verbatim excerpts. A lenient score adds a token-level fallback.
- **Faithfulness for LLMs**: the probability of each label is computed as a continuation of the answer prefix, renormalised over the three labels, under the same prompt. Comprehensiveness and sufficiency follow ERASER, and each is compared with a random rationale of the same length.
- **Encoder rationales**: the top 5 tokens by last-layer [CLS] attention, matching the top-k setting of the HateXplain code.
- **IOU F1**: reported with contiguous predicted tokens merged into spans, and also with one span per predicted token. The second convention is the one behind the published HateXplain values.

## References

- Mathew, B., Saha, P., Yimam, S. M., Biemann, C., Goyal, P., and Mukherjee, A. (2021). HateXplain: A Benchmark Dataset for Explainable Hate Speech Detection. *Proceedings of the AAAI Conference on Artificial Intelligence*, 35(17). https://doi.org/10.1609/aaai.v35i17.17745
- DeYoung, J., Jain, S., Rajani, N. F., Lehman, E., Xiong, C., Socher, R., and Wallace, B. C. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models. *Proceedings of ACL 2020*. https://aclanthology.org/2020.acl-main.408/
