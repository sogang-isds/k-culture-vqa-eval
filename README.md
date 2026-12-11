# K-Culture-VQA Evaluation

[K-Culture-VQA](https://huggingface.co/datasets/SOGANG-ISDS/K-Culture-VQA) 벤치마크로 비전-언어 모델(VLM)의 한국 문화 이해를 평가하는 코드입니다.

Evaluation code for **K-Culture-VQA**, a Korean-culture multiple-choice VQA benchmark (516 items, one image + dialogue + question + four options each). English summary [below](#english).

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

### 2. 평가 실행

```bash
uv run kvqa-eval run --model Qwen/Qwen2.5-VL-7B-Instruct \
    --base-url http://localhost:8000/v1 --out results/qwen2.5-vl-7b.jsonl
```

- 기본은 `dialogue`, `image_dialogue` 두 조건 × 516문항 × 보기 순서 4가지 = 4,128회 호출입니다.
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

## English

**What it does.** Loads K-Culture-VQA (local folder or the gated Hub repo `SOGANG-ISDS/K-Culture-VQA`), builds the exact prompts used in the original experiments, asks each question four times with the options cyclically shifted, calls any OpenAI-compatible endpoint (`vllm serve`, OpenAI, ...), and reports accuracy per model / condition / story type plus paired qid-level bootstrap 95% CIs for the difference between two conditions.

**Conditions.** `dialogue` (text only) and `image_dialogue` (image + dialogue) reproduce the original setup; `question` and `image_question` drop the dialogue for diagnostics. The dialogue is part of the task input.

**Quick start.**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # install uv
uv sync --extra vllm                                 # this package + vLLM (Linux, CUDA 13 driver)
uv run vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000 \
    --max-model-len 8192 --limit-mm-per-prompt '{"image": 1}'   # fits one 24GB GPU
# if FlashInfer fails to build with an old CUDA toolkit: prefix VLLM_USE_FLASHINFER_SAMPLER=0

# in another terminal, inside this repo
uv run kvqa-eval run --model Qwen/Qwen2.5-VL-7B-Instruct --out results/qwen.jsonl
uv run kvqa-eval report results/*.jsonl
```

Responses with no extractable A–D letter are scored wrong and counted as `invalid`; backend errors abort the run and are never scored. Re-running with the same `--out` resumes.

## 라이선스 / License

Apache-2.0. 데이터셋의 이용 조건은 [데이터셋 카드](https://huggingface.co/datasets/SOGANG-ISDS/K-Culture-VQA)를 따릅니다.

## 사사 / Acknowledgment

본 연구는 대한민국 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원(IITP)의 지원을 받아 수행되었습니다 (No. RS-2024-00343989, 사회적·윤리적 학습을 위한 데이터 특성 및 생성 AI 모델의 윤리성 강화 기술 개발).

This work was supported by the Institute of Information & Communications Technology Planning & Evaluation (IITP) grant funded by the Korea government (MSIT) (No. RS-2024-00343989, Enhancing the Ethics of Data Characteristics and Generation AI Models for Social and Ethical Learning).
