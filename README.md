# microgpt

순수 파이썬으로 GPT, BPE 토크나이저, 작은 VLM의 핵심 동작을 직접 살펴보는 교육용 예제 모음입니다.

외부 머신러닝 프레임워크 없이 `math`, `random` 같은 표준 라이브러리만 사용합니다.

## Repository Structure

```text
.
├── assets/          # 포스터와 시각 자료
├── data/            # 예제 학습 입력 데이터
├── examples/        # 실행 가능한 단일 파일 예제
├── .gitignore
└── README.md
```

## Examples

- `examples/microgpt.py`: 한글 이름 데이터로 문자 단위 microGPT를 학습하고 샘플을 생성합니다.
- `examples/microgpt_bpe.py`: BPE 병합 과정을 보여주고, 서브워드 토큰으로 작은 GPT를 학습합니다.
- `examples/microvlm.py`: 9x9 RGB 격자 이미지를 보고 한글 캡션을 생성하는 작은 VLM 예제입니다.

## Quick Start

Python 3만 있으면 바로 실행할 수 있습니다.

```bash
python examples/microgpt_bpe.py --steps 20 --samples 5
```

짧게 동작만 확인하려면 학습 스텝을 줄여 실행합니다.

```bash
MICROGPT_STEPS=5 MICROGPT_SAMPLES=3 python examples/microgpt.py
MICROVLM_STEPS=5 MICROVLM_SAMPLES=3 python examples/microvlm.py
```

`examples/microgpt.py`는 기본적으로 `data/input.txt`를 읽습니다. 다른 입력 파일을 쓰려면 `MICROGPT_INPUT` 환경 변수를 지정합니다.

```bash
MICROGPT_INPUT=data/input.txt python examples/microgpt.py
```

## Visuals

![microGPT poster](assets/microgpt_mockup_poster.png)
![BPE poster](assets/bpe_mockup_poster.png)
![microVLM poster](assets/vlm_mockup_poster.png)
