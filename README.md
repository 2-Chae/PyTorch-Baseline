# PyTorch Baseline

어느 프로젝트에나 가져다 쓸 수 있는 PyTorch 분류 베이스라인.
[kuangliu/pytorch-cifar](https://github.com/kuangliu/pytorch-cifar) 기반으로 cookiecutter 구조로 재구성.

---

## 구조

```
.
├── .env                  # 로컬 환경 변수 (gitignore)
├── .env.example          # 환경 변수 템플릿
├── configs.py            # Config 데이터클래스 (.env 로드)
├── data.py               # DataLoader 팩토리
├── train.py              # 학습 진입점
├── evaluate.py           # 평가 진입점
├── models/
│   ├── __init__.py       # MODEL_REGISTRY + build_model()
│   └── resnet.py         # ResNet-18/34/50/101/152
└── utils/
    ├── __init__.py
    ├── misc.py           # set_seed, get_device, progress_bar
    ├── metrics.py        # AverageMeter, accuracy (top-k)
    └── checkpoint.py     # save_checkpoint, load_checkpoint
```

---

## 빠른 시작

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 환경 변수 설정
cp .env.example .env
# .env 편집 후 원하는 값으로 변경

# 3. 학습
python train.py

# CLI로 직접 오버라이드도 가능
python train.py --model resnet50 --epochs 100 --lr 0.01

# 4. 체크포인트에서 이어서 학습
python train.py --resume

# 5. 평가
python evaluate.py --ckpt checkpoints/baseline_best.pth
```

---

## 설정 (.env)

| 변수 | 기본값 | 설명 |
|------|--------|------|
| `EXP_NAME` | `baseline` | 실험 이름 (체크포인트 파일명에 사용) |
| `DATA_DIR` | `./data` | 데이터셋 저장 경로 |
| `EPOCHS` | `200` | 총 에폭 수 |
| `BATCH_SIZE` | `128` | 배치 크기 |
| `LR` | `0.1` | 초기 학습률 |
| `WEIGHT_DECAY` | `5e-4` | 가중치 감쇠 |
| `CKPT_DIR` | `./checkpoints` | 체크포인트 저장 경로 |
| `DEVICE` | `auto` | `auto` / `cpu` / `cuda` / `mps` |
| `SEED` | `42` | 랜덤 시드 |

---

## 새 모델 추가

1. `models/` 에 새 파일 작성 (e.g. `models/vgg.py`)
2. `models/__init__.py` 의 `MODEL_REGISTRY` 에 등록

```python
from .vgg import VGG16
MODEL_REGISTRY["vgg16"] = VGG16
```

3. 학습 시 `--model vgg16` 또는 `.env` 에서 `MODEL=vgg16` 설정

---

## 새 데이터셋 추가

`data.py` 의 `_STATS`, `_NUM_CLASSES`, `_DATASET_CLS` 딕셔너리에 추가하거나
`build_loaders()` 를 직접 확장합니다.
