# K-Culture-VQA Evaluation

**English** | [한국어](README.md)

Evaluation code for [K-Culture-VQA](https://huggingface.co/datasets/SOGANG-ISDS/K-Culture-VQA), a benchmark that measures how well vision-language models (VLMs) understand Korean culture. The current version (v2.0 update) has 514 multiple-choice items, each with one image, a dialogue, a question, and four options.

## What it does

- Loads the dataset and builds prompts **identical, character for character,** to those of the original experiments.
- Asks every question four times with the options cyclically shifted (shifts 0–3) to cancel out position bias.
- Calls the model through any OpenAI-compatible API (`vllm serve`, OpenAI, ...) and saves results as JSONL. If a run is interrupted, running it again resumes where it stopped.
- Reports accuracy per condition and story type, and the 95% confidence interval for the difference between two conditions (paired bootstrap over items).

## Conditions

| Condition | Input | Note |
|---|---|---|
| `dialogue` | dialogue + question + options | original setup (text only) |
| `image_dialogue` | image + dialogue + question + options | original setup (default comparison) |
| `question` | question + options | extra diagnostic |
| `image_question` | image + question + options | extra diagnostic (can the image alone answer it?) |

The dialogue is part of the task input. Image + question alone is a different task from the original.

## Installation

### 1. Install uv

This project uses the Python package manager [uv](https://docs.astral.sh/uv/). Skip this if you already have it.

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# or with pip
pip install uv
```

Open a new terminal afterwards and check with `uv --version`.

### 2. Install the evaluation code

```bash
git clone https://github.com/sogang-isds/k-culture-vqa-eval
cd k-culture-vqa-eval
uv sync            # or: pip install -e .
```

The dataset is public but gated. Request access on Hugging Face, then log in with `hf auth login`. If you already have a local copy, pass it with `--data <folder>`.

### 3. Install vLLM in the same environment (optional, Linux with an NVIDIA GPU)

This installs the model server (vLLM) in the **same environment** as the evaluation code.

```bash
uv sync --extra vllm
```

- Keep `--extra vllm` whenever you run `uv sync` again; without it, vLLM is removed. (`uv run` does not remove it.)
- vLLM and PyTorch on PyPI are built for CUDA 13. The `CUDA Version` in the top right of `nvidia-smi` must be 13.0 or higher (driver 580+).
- With an older driver, install into a separate environment with `uv pip install vllm --torch-backend=auto` instead. It picks the PyTorch build that matches your CUDA.
- Calling a `vllm` installed in another environment (e.g. conda) can mix versions and cause errors such as `libcudart.so.13`. Always launch it with `uv run`, as shown below.
- If you use another OpenAI-compatible server (Ollama, LM Studio, the OpenAI API, ...), you do not need vLLM.
- The original experiments used vLLM 0.19.1.

## Usage

### 1. Start a model server (e.g. vLLM)

```bash
CUDA_VISIBLE_DEVICES=0 uv run vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000 \
    --max-model-len 8192 \
    --limit-mm-per-prompt '{"image": 1}'
```

A 7–8B model fits on one 24GB GPU (e.g. RTX A5000). Leave the server running in this terminal and run the evaluation from another terminal in the same folder.

| Option | Meaning |
|---|---|
| `CUDA_VISIBLE_DEVICES=0` | Which GPU to use. Check free GPUs with `nvidia-smi`. |
| `--max-model-len 8192` | Maximum input + output length. One image (about 1,400 tokens) plus a short dialogue fits easily in 8K. Without it, vLLM reserves memory for the model default (about 128K) and may hit `CUDA out of memory` on a 24GB GPU. |
| `--limit-mm-per-prompt '{"image": 1}'` | Limits each request to one image, which lowers reserved memory. |
| `--tensor-parallel-size 2` | (Optional) Splits the model over two GPUs. Use with `CUDA_VISIBLE_DEVICES=0,1` when a model does not fit on one. |

**Troubleshooting**

- `nvcc fatal : Unknown option '--compress-mode=size'` (FlashInfer build failure): the CUDA toolkit on the machine (`/usr/local/cuda`) is too old to compile the FlashInfer sampler. Disable it by prefixing `VLLM_USE_FLASHINFER_SAMPLER=0`. This evaluation uses temperature 0 (greedy), so results are unaffected.

  ```bash
  VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=0 uv run vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000 \
      --max-model-len 8192 --limit-mm-per-prompt '{"image": 1}'
  ```

- To evaluate several models quickly, run one server per GPU rather than combining GPUs (e.g. `CUDA_VISIBLE_DEVICES=1 ... --port 8001`), and point the evaluation at the matching port with `--base-url http://localhost:8001/v1`.

**Per-model server settings** (vLLM 0.35.0, RTX A5000 24GB)

All models use the default options above (`--max-model-len 8192 --limit-mm-per-prompt '{"image": 1}'`). Only the models below needed extra or different options.

| Model | GPUs | Extra server options | Extra eval options |
|---|---|---|---|
| `Qwen/Qwen2.5-VL-7B-Instruct` | 1 | – | – |
| `Qwen/Qwen3-VL-8B-Instruct` | 1 | – | – |
| `Qwen/Qwen3.5-9B` | 1 | `--max-num-seqs 64` | `--extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'` |
| `OpenGVLab/InternVL3_5-8B-HF` | 1 | – | – |
| `google/gemma-4-E4B-it` | 1 | – | – |
| `HuggingFaceM4/Idefics3-8B-Llama3` | 1 | – | – |
| `CohereLabs/aya-vision-8b` | 1 | – | – |
| `google/gemma-3-12b-it` | 2 | `--tensor-parallel-size 2 --attention-backend TRITON_ATTN` | – |
| `NCSOFT/VARCO-VISION-2.0-14B` | 2 | `--tensor-parallel-size 2 --max-model-len 16384 --max-num-batched-tokens 16384 --encoder-cache-size 16384` | – |

- **Qwen3.5-9B**: with the default (256 concurrent sequences) the server fails with `max_num_seqs (256) exceeds ... Mamba cache blocks`. Lower it to 64. Thinking mode must also be off so the model answers within 32 tokens.
- **gemma-3-12b**: the default attention backend (FlashInfer) cannot be built for this model's head size (head_dim 256) with an old CUDA toolkit, and the server dies. Switch to `--attention-backend TRITON_ATTN`.
- **VARCO-VISION-2.0-14B**: large images produce more than 5,800 image tokens, which exceeds the default encoder cache, and those requests are rejected with HTTP 400. Raise the cache and batched-token limits to 16K.
- `naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B` did not start on vLLM 0.35.0 because its audio part (`audio_model`) could not be loaded.
- The first launch of a model downloads it, which can take minutes to tens of minutes. Pre-download with `uv run hf download <model>` so the server starts right away. Some models (gemma, aya, ...) require accepting their terms on the Hugging Face model page.

### 2. Run the evaluation

```bash
uv run kvqa-eval run --model Qwen/Qwen2.5-VL-7B-Instruct \
    --base-url http://localhost:8000/v1 --out results/qwen2.5-vl-7b.jsonl
```

- By default this runs the `dialogue` and `image_dialogue` conditions × 514 items × 4 option orders = 4,112 calls (v2.0 update).
- Choose conditions with e.g. `--conditions image_question,question`.
- Try `--limit 10` first for a quick check.
- Raising concurrency with e.g. `--workers 8` lets vLLM batch requests and speeds things up (default 4).
- Generation defaults match the original experiments (temperature 0, at most 32 tokens).
- For models with a thinking mode, turn it off with `--extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'`.
- For recent OpenAI models, use `--base-url https://api.openai.com/v1 --max-tokens-field max_completion_tokens --temperature none` and set the `OPENAI_API_KEY` environment variable.

### 3. Aggregate results

```bash
uv run kvqa-eval report results/*.jsonl
uv run kvqa-eval report results/*.jsonl --compare image_question,question --json
```

Prints accuracy per model, condition, and story type (`single_event`, `sequential_or_multi_scene`, `simultaneous_multi_action`), and the accuracy difference (A − B) between the two conditions given with `--compare A,B`, with its 95% confidence interval.

### Inspect prompts only

```bash
uv run kvqa-eval prompts --limit 1
```

## Reference results

Open models that fit on one or two 24GB GPUs, evaluated with this code on the **v2.0 update (2026-12-17, 514 items, Hugging Face tag `v2`)**. Each model was called 4,112 times with the default settings (temperature 0, at most 32 tokens, 4 option orders). Server settings follow the [per-model server settings](#1-start-a-model-server-eg-vllm).

| Model | Dialogue only (`dialogue`) | Image + dialogue (`image_dialogue`) | Image effect [95% CI] |
|---|---:|---:|---|
| Qwen3.5-9B | **91.49** | **97.37** | **+5.9** [+4.2, +7.6] |
| Qwen3-VL-8B-Instruct | 90.47 | 97.32 | **+6.9** [+5.0, +8.9] |
| gemma-3-12b-it | 91.00 | 94.70 | **+3.7** [+2.0, +5.4] |
| gemma-4-E4B-it | 91.34 | 94.50 | **+3.2** [+1.9, +4.6] |
| VARCO-VISION-2.0-14B | 89.30 | 93.43 | **+4.1** [+2.4, +6.0] |
| InternVL3.5-8B | 87.21 | 91.00 | **+3.8** [+2.1, +5.5] |
| Qwen2.5-VL-7B-Instruct | 83.80 | 89.40 | **+5.6** [+3.9, +7.3] |
| Idefics3-8B-Llama3 | 82.68 | 83.61 | +0.9 [−1.2, +3.1] |
| aya-vision-8b | 69.36 | 82.98 | **+13.6** [+11.1, +16.2] |

- Accuracy is in %; the image effect is `image_dialogue − dialogue` in percentage points, with a paired item-level bootstrap CI. Bold effects have a CI that excludes 0, i.e. a statistically clear difference.
- To reproduce on the same data, download it with `hf download SOGANG-ISDS/K-Culture-VQA --repo-type dataset --revision v2 --local-dir data/v2`, run with `--data data/v2`, and summarize with `uv run kvqa-eval report results/*.jsonl`. A different vLLM version or GPU may shift the numbers by about 0.1–0.2 points.
- **aya-vision-8b** under `dialogue` produced 288 responses (14%) that started explaining instead of giving a letter and were cut off at 32 tokens; they are scored wrong (only 4 under `image_dialogue`). Much of its large image effect comes from this difference in answer format.
- **gemma-4-E4B-it** refused to answer some low-information items, giving 12 `invalid` responses across both conditions.

### Results by subset

Subsets as defined in the [dataset card](https://huggingface.co/datasets/SOGANG-ISDS/K-Culture-VQA). Each cell is `dialogue only → image + dialogue` accuracy (%).

| Model | Image-dependent 64 | Difficulty 43 | Rest 412 |
|---|---|---|---|
| Qwen3.5-9B | 48.4 → 87.1 | 93.0 → 100.0 | 98.0 → 98.7 |
| Qwen3-VL-8B-Instruct | 40.2 → 91.8 | 87.2 → 93.6 | 98.2 → 98.5 |
| gemma-3-12b-it | 50.0 → 78.5 | 84.9 → 86.6 | 97.5 → 97.7 |
| gemma-4-E4B-it | 50.4 → 71.1 | 85.5 → 89.5 | 98.0 → 98.5 |
| VARCO-VISION-2.0-14B | 50.0 → 86.3 | 80.2 → 80.2 | 96.0 → 95.6 |
| InternVL3.5-8B | 36.7 → 72.7 | 61.0 → 64.5 | 97.4 → 96.4 |
| Qwen2.5-VL-7B-Instruct | 37.5 → 74.2 | 53.5 → 54.1 | 93.5 → 95.0 |
| Idefics3-8B-Llama3 | 32.4 → 62.5 | 51.7 → 48.3 | 92.9 → 90.3 |
| aya-vision-8b | 19.5 → 53.5 | 37.8 → 45.9 | 79.9 → 90.9 |
| Mean of 9 | 40.6 → 75.3 | 70.5 → 73.6 | 94.6 → 95.7 |

- **Image-dependent** items average 40.6% from the dialogue alone (25% is chance) and 75.3% with the image. Most of the overall image effect comes from these 64 items.
- **Difficulty** items have harder distractors and spread the models widely (45.9–100% with the image). The distractors were chosen from the gap between InternVL3.5-8B / Qwen2.5-VL-7B and Qwen3-VL-8B / Qwen3.5-9B, so these four models' difficulty scores may be biased up or down relative to other models.
- The two subsets share 5 items. "Rest" is every item in neither subset.

<details>
<summary>Earlier results: v1 (516 items)</summary>

The same code and settings on v1 (first release, 2026-11-16, tag `v1`). Items and options differ, so these are not directly comparable with the tables above.

| Model | Dialogue only | Image + dialogue | Image effect [95% CI] |
|---|---:|---:|---|
| Qwen3.5-9B | 91.33 | 92.83 | **+1.5** [+0.5, +2.6] |
| gemma-3-12b-it | 90.16 | 90.50 | +0.3 [−0.8, +1.6] |
| gemma-4-E4B-it | 89.49 | 90.26 | +0.8 [−0.3, +1.8] |
| VARCO-VISION-2.0-14B | 89.24 | 90.16 | +0.9 [−0.4, +2.3] |
| InternVL3.5-8B | 89.49 | 90.07 | +0.6 [−0.6, +1.8] |
| Qwen3-VL-8B-Instruct | 88.08 | 89.63 | **+1.6** [+0.3, +2.8] |
| Qwen2.5-VL-7B-Instruct | 86.43 | 88.86 | **+2.4** [+1.3, +3.6] |
| Idefics3-8B-Llama3 | 85.71 | 85.22 | −0.5 [−2.1, +1.2] |
| aya-vision-8b | 73.59 | 84.06 | **+10.5** [+8.0, +13.0] |

</details>

## Scoring rules

- One letter A–D is extracted from each response. If none can be extracted, the response is scored **wrong** (and counted separately as `invalid`).
- Server errors (network or HTTP) are never written to the results, so they cannot leak into scores.
- If the server cannot be reached (e.g. while restarting), the client waits up to 2 minutes and retries. Change this with e.g. `--server-wait 300`. Restarting the vLLM server mid-run does not stop the evaluation as long as it comes back within that time.
- If it still fails, requests not yet sent are cancelled, responses already received are saved, and the run stops. Running the same command again fills in only what is missing.
- 4xx errors such as a wrong model name will not go away by waiting, so the run stops immediately.
- Re-applying this code's answer extraction to the 24,768 responses of the original experiments agrees with the original extraction on 24,755 (99.95%). The other 13 are all `<think>` responses cut off before giving an answer within 32 tokens, which this code scores as wrong.

## Result file format

One response per line:

```json
{"model": "...", "qid": "1", "condition": "image_dialogue", "shift": 0, "story_type": "sequential_or_multi_scene",
 "category": "Music, Sports and Arts", "gold": "A", "pred": "A", "correct": true, "invalid": false,
 "raw_output": "A", "prompt_sha256": "..."}
```

## Tests

```bash
uv run pytest
```

## License

Apache-2.0. Use of the dataset follows its [dataset card](https://huggingface.co/datasets/SOGANG-ISDS/K-Culture-VQA).

## Acknowledgment

This work was supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (No. RS-2024-00343989, Enhancing the Ethics of Data Characteristics and Generation AI Models for Social and Ethical Learning).
