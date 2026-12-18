# K-Culture-VQA Evaluation

[English](README.en.md) | **한국어**

[K-Culture-VQA](https://huggingface.co/datasets/SOGANG-ISDS/K-Culture-VQA) 벤치마크로 비전-언어 모델(VLM)의 한국 문화 이해를 평가하는 코드입니다.

## 무엇을 하나요

- 데이터셋을 불러와 원래 실험과 **글자 하나까지 같은 프롬프트**를 만듭니다.
- 보기 순서를 4가지로 돌려 가며(cyclic shift 0–3) 물어봅니다. 보기 위치에 따른 치우침을 상쇄하기 위해서입니다.
- OpenAI 호환 API(`vllm serve`, OpenAI 등)로 모델을 호출하고 결과를 JSONL로 저장합니다. 중간에 끊겨도 다시 실행하면 이어서 합니다.
- 조건별·이야기 유형별 정확도와, 두 조건 간 차이의 95% 신뢰구간(문항 단위 paired bootstrap)을 계산합니다.

## 평가 조건

| 조건 | 입력 | 비고 |
|---|---|---|
| `dialogue` | 대화 + 질문 + 보기 | 원 실험 조건 (텍스트만) |
| `image_dialogue` | 이미지 + 대화 + 질문 + 보기 | 원 실험 조건 (기본 비교 대상) |
| `question` | 질문 + 보기 | 추가 진단용 |
| `image_question` | 이미지 + 질문 + 보기 | 추가 진단용 (이미지만으로 풀 수 있는지) |

대화도 입력의 일부입니다. 이미지와 질문만으로는 원래와 다른 과제가 됩니다.

## 설치

### 1. uv 설치

이 프로젝트는 파이썬 패키지 관리 도구 [uv](https://docs.astral.sh/uv/)를 씁니다. 이미 있으면 건너뛰세요.

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 또는 pip으로
pip install uv
```

설치 후 터미널을 새로 열고 `uv --version`으로 확인하세요.

### 2. 평가 코드 설치

```bash
git clone https://github.com/sogang-isds/k-culture-vqa-eval
cd k-culture-vqa-eval
uv sync            # 또는 pip install -e .
```

데이터셋은 공개되어 있지만 접근 승인이 필요합니다(gated). Hugging Face에서 접근을 요청한 뒤 `hf auth login`으로 로그인하세요. 이미 받아 둔 폴더가 있으면 `--data <폴더>`로 지정하면 됩니다.

### 3. vLLM 함께 설치 (선택, NVIDIA GPU가 있는 Linux)

모델 서버(vLLM)를 평가 코드와 **같은 환경**에 설치합니다.

```bash
uv sync --extra vllm
```

- 나중에 `uv sync`를 다시 할 때도 `--extra vllm`을 붙이세요. 빼면 vLLM이 지워집니다. (`uv run`은 지우지 않습니다.)
- PyPI의 vLLM과 PyTorch는 CUDA 13용입니다. `nvidia-smi` 오른쪽 위의 `CUDA Version`이 13.0 이상(드라이버 580 이상)이어야 합니다.
- 드라이버가 더 오래되었다면 이 방법 대신 별도 환경에 `uv pip install vllm --torch-backend=auto`로 설치하세요. 서버의 CUDA에 맞는 PyTorch를 자동으로 고릅니다.
- conda 등 다른 환경에 깔린 `vllm`을 그대로 부르면 버전이 섞여 `libcudart.so.13` 같은 오류가 날 수 있습니다. 아래처럼 항상 `uv run`으로 실행하세요.
- 다른 OpenAI 호환 서버(Ollama, LM Studio, OpenAI API 등)를 쓴다면 vLLM은 필요 없습니다.
- 참고로 원 실험은 vLLM 0.19.1로 돌렸습니다.

## 사용법

### 1. 모델 서버 띄우기 (예: vLLM)

```bash
CUDA_VISIBLE_DEVICES=0 uv run vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000 \
    --max-model-len 8192 \
    --limit-mm-per-prompt '{"image": 1}'
```

7–8B 모델은 24GB GPU 1장(예: RTX A5000)으로 충분합니다. 서버는 이 터미널에 띄워 두고, 평가는 다른 터미널의 같은 폴더에서 실행합니다.

| 옵션 | 설명 |
|---|---|
| `CUDA_VISIBLE_DEVICES=0` | 쓸 GPU 번호. `nvidia-smi`로 비어 있는 GPU를 확인하세요. |
| `--max-model-len 8192` | 최대 입력+출력 길이. 이 평가는 이미지 1장(약 1,400토큰)과 짧은 대화라 8K면 충분합니다. 지정하지 않으면 모델 기본값(약 128K)만큼 메모리를 미리 잡아 24GB GPU에서 `CUDA out of memory`가 날 수 있습니다. |
| `--limit-mm-per-prompt '{"image": 1}'` | 요청당 이미지 1장으로 제한해 미리 잡는 메모리를 줄입니다. |
| `--tensor-parallel-size 2` | (선택) 모델을 GPU 2장에 나눠 올립니다. `CUDA_VISIBLE_DEVICES=0,1`과 함께 씁니다. 큰 모델이 1장에 안 들어갈 때 사용하세요. |

**문제 해결**

- `nvcc fatal : Unknown option '--compress-mode=size'` (FlashInfer 빌드 실패): 서버의 CUDA 툴킷(`/usr/local/cuda`)이 오래되어 FlashInfer 샘플러를 컴파일하지 못한 경우입니다. 앞에 `VLLM_USE_FLASHINFER_SAMPLER=0`을 붙여 끄세요. 이 평가는 temperature 0(가장 확률 높은 답 선택)이라 결과에 영향이 없습니다.

  ```bash
  VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=0 uv run vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000 \
      --max-model-len 8192 --limit-mm-per-prompt '{"image": 1}'
  ```

- 여러 모델을 빨리 돌리려면 GPU를 묶기보다 GPU마다 서버를 하나씩 띄우세요(예: `CUDA_VISIBLE_DEVICES=1 ... --port 8001`). 평가할 때는 `--base-url http://localhost:8001/v1`처럼 포트를 맞춥니다.

**모델별 서버 설정** (vLLM 0.35.0, RTX A5000 24GB 기준)

모든 모델에 위의 기본 옵션(`--max-model-len 8192 --limit-mm-per-prompt '{"image": 1}'`)을 쓰고, 아래 모델만 옵션을 더하거나 바꿨습니다.

| 모델 | GPU | 추가 서버 옵션 | 추가 평가 옵션 |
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

- **Qwen3.5-9B**: 기본값(동시 처리 256개)으로 띄우면 `max_num_seqs (256) exceeds ... Mamba cache blocks` 오류로 서버가 뜨지 않습니다. 동시 처리 수를 64로 줄이세요. thinking 모드도 꺼야 32토큰 안에 답을 냅니다.
- **gemma-3-12b**: 기본 어텐션(FlashInfer)이 이 모델의 크기(head_dim 256)를 오래된 CUDA 툴킷으로 빌드하지 못해 서버가 죽습니다. `--attention-backend TRITON_ATTN`으로 바꾸면 됩니다.
- **VARCO-VISION-2.0-14B**: 큰 이미지는 이미지 토큰이 5,800개가 넘어 기본 인코더 캐시보다 커지고, 그 요청은 HTTP 400으로 거절됩니다. 캐시와 배치 토큰 수를 16K로 늘리세요.
- `naver-hyperclovax/HyperCLOVAX-SEED-Omni-8B`는 vLLM 0.35.0에서 음성 처리 부분(`audio_model`)을 불러오지 못해 서버가 뜨지 않았습니다.
- 모델을 처음 띄울 때는 내려받느라 몇 분에서 수십 분이 걸립니다. 미리 `uv run hf download <모델>`로 받아 두면 서버가 바로 뜹니다. gemma·aya 등 일부 모델은 Hugging Face 모델 페이지에서 이용 동의가 필요합니다.

### 2. 평가 실행

```bash
uv run kvqa-eval run --model Qwen/Qwen2.5-VL-7B-Instruct \
    --base-url http://localhost:8000/v1 --out results/qwen2.5-vl-7b.jsonl
```

- 기본은 `dialogue`, `image_dialogue` 두 조건 × 514문항 × 보기 순서 4가지 = 4,112회 호출입니다.
- `--conditions image_question,question`처럼 조건을 고를 수 있습니다.
- `--limit 10`으로 먼저 조금만 돌려 보세요.
- `--workers 8`처럼 동시 요청 수를 늘리면 vLLM이 요청을 묶어 처리해 빨라집니다(기본 4).
- 생성 설정 기본값은 원 실험과 같습니다(temperature 0, 최대 32토큰).
- thinking 모드가 있는 모델은 `--extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'`로 끕니다.
- OpenAI 최신 모델은 `--base-url https://api.openai.com/v1 --max-tokens-field max_completion_tokens --temperature none`처럼 지정하고, `OPENAI_API_KEY` 환경변수를 설정합니다.

### 3. 결과 집계

```bash
uv run kvqa-eval report results/*.jsonl
uv run kvqa-eval report results/*.jsonl --compare image_question,question --json
```

모델 · 조건 · 이야기 유형(`single_event`, `sequential_or_multi_scene`, `simultaneous_multi_action`)별 정확도와, `--compare A,B`로 지정한 두 조건의 정확도 차이(A − B)와 95% 신뢰구간을 출력합니다.

### 프롬프트만 확인하기

```bash
uv run kvqa-eval prompts --limit 1
```

## 참고 결과

이 코드로 24GB GPU 1–2장에 올라가는 공개 모델들을 평가한 결과입니다. 데이터는 **v2.0 갱신본(2026-12-17, 514문항, Hugging Face 태그 `v2`)** 이고, 기본 설정(temperature 0, 최대 32토큰, 보기 순서 4가지)으로 모델마다 4,112회 호출했습니다. 서버 설정은 [모델별 서버 설정](#1-모델-서버-띄우기-예-vllm)을 따랐습니다.

| 모델 | 대화만 (`dialogue`) | 이미지 + 대화 (`image_dialogue`) | 이미지 효과 [95% CI] |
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

- 정확도는 %, 이미지 효과는 `image_dialogue − dialogue`(%p)입니다. 신뢰구간은 문항 단위 paired bootstrap입니다. 굵게 표시한 효과는 신뢰구간에 0이 들어가지 않는, 즉 통계적으로 뚜렷한 차이입니다.
- 같은 데이터로 다시 재려면 `hf download SOGANG-ISDS/K-Culture-VQA --repo-type dataset --revision v2 --local-dir data/v2`로 받은 뒤 `--data data/v2`를 붙여 실행하고, `uv run kvqa-eval report results/*.jsonl`로 집계하세요. vLLM 버전이나 GPU가 다르면 0.1–0.2%p 정도 달라질 수 있습니다.
- **aya-vision-8b**의 `dialogue` 결과에는 답(A–D) 대신 설명부터 쓰다가 32토큰에서 잘린 응답이 288개(14%) 있어 오답으로 셌습니다(`image_dialogue`는 4개). 큰 이미지 효과의 상당 부분은 이 응답 형식 차이 때문입니다.
- **gemma-4-E4B-it**은 정보가 거의 없는 일부 문항에서 답을 거부해 `invalid`가 12개(두 조건 합) 나왔습니다.

### 하위 집합별 결과

데이터셋 카드의 [하위 집합](https://huggingface.co/datasets/SOGANG-ISDS/K-Culture-VQA#하위-집합) 기준입니다. 칸마다 `대화만 → 이미지 + 대화` 정확도(%)입니다.

| 모델 | 이미지 의존 64 | 난이도 43 | 나머지 412 |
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
| 9개 평균 | 40.6 → 75.3 | 70.5 → 73.6 | 94.6 → 95.7 |

- **이미지 의존** 문항은 대화만으로는 평균 40.6%(넷 중 하나를 찍으면 25%)에 그치고, 이미지를 넣으면 75.3%로 오릅니다. 전체 점수의 이미지 효과는 대부분 이 64문항에서 나옵니다.
- **난이도** 문항은 오답 보기를 바꿔 모델 사이 차이가 크게 벌어집니다(이미지 + 대화 45.9–100%). 이 오답 보기는 InternVL3.5-8B·Qwen2.5-VL-7B와 Qwen3-VL-8B·Qwen3.5-9B의 차이를 보고 골랐으므로, 이 네 모델의 난이도 점수는 다른 모델보다 유리하거나 불리할 수 있습니다.
- 두 하위 집합은 5문항이 겹칩니다. '나머지'는 어디에도 들지 않은 문항입니다.

<details>
<summary>이전 결과: v1 (516문항)</summary>

같은 코드와 설정으로 v1(2026-11-16 최초 공개본, 태그 `v1`)을 잰 결과입니다. 문항과 보기가 달라 위 표와 바로 비교할 수 없습니다.

| 모델 | 대화만 | 이미지 + 대화 | 이미지 효과 [95% CI] |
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

## 채점 규칙

- 응답에서 A–D 중 하나를 뽑습니다. 뽑지 못하면 **오답**으로 셉니다(`invalid` 개수는 따로 보고).
- 서버 오류(네트워크·HTTP)는 결과에 쓰지 않습니다. 오류가 점수에 섞이지 않게 하기 위해서입니다.
- 서버에 연결할 수 없으면(재시작 중 등) 최대 2분까지 기다렸다가 다시 시도합니다. 시간은 `--server-wait 300`처럼 바꿀 수 있습니다. 평가 도중 vLLM 서버를 다시 띄워도 그 안에 뜨면 평가는 끊기지 않습니다.
- 그래도 실패하면 아직 보내지 않은 요청은 취소하고, 이미 받은 응답은 저장한 뒤 멈춥니다. 같은 명령을 다시 실행하면 빠진 것만 이어서 합니다.
- 잘못된 모델 이름처럼 4xx 오류는 기다려도 해결되지 않으므로 바로 멈춥니다.
- 원 실험의 응답 24,768개에 이 코드의 정답 추출을 다시 적용하면 24,755개(99.95%)가 원래 추출 결과와 같습니다. 다른 13개는 모두 32토큰 안에 답을 내지 못하고 끊긴 `<think>` 응답으로, 이 코드는 오답으로 셉니다.

## 결과 파일 형식

한 줄에 응답 하나:

```json
{"model": "...", "qid": "1", "condition": "image_dialogue", "shift": 0, "story_type": "sequential_or_multi_scene",
 "category": "Music, Sports and Arts", "gold": "A", "pred": "A", "correct": true, "invalid": false,
 "raw_output": "A", "prompt_sha256": "..."}
```

## 테스트

```bash
uv run pytest
```

## 라이선스 / License

Apache-2.0. 데이터셋의 이용 조건은 [데이터셋 카드](https://huggingface.co/datasets/SOGANG-ISDS/K-Culture-VQA)를 따릅니다.

## 사사 / Acknowledgment

본 연구는 대한민국 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원(IITP)의 지원을 받아 수행되었습니다 (No. RS-2024-00343989, 사회적·윤리적 학습을 위한 데이터 특성 및 생성 AI 모델의 윤리성 강화 기술 개발).

This work was supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (No. RS-2024-00343989, Enhancing the Ethics of Data Characteristics and Generation AI Models for Social and Ethical Learning).
