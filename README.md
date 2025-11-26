# State Farm Driver Detection

State Farm Distracted Driver Detection 대회를 위한 딥러닝 모델 구현 프로젝트입니다.

## 프로젝트 구조

```
statefarm_driver_detection/
├── src/                    # 소스 코드
│   ├── models/             # 모델 정의
│   │   ├── vgg19.py       # VGG19-BN 모델
│   │   └── cbam.py        # CBAM attention 모듈
│   ├── data/              # 데이터 처리
│   │   └── dataset.py     # 데이터셋 및 로더
│   ├── utils/             # 유틸리티
│   │   └── loss.py        # Loss 함수
│   └── visualization/     # 시각화
│       └── visualize.py   # 데이터 시각화
├── scripts/               # 실행 스크립트
│   ├── train.py          # 학습 스크립트 (설정 포함)
│   └── predict.py        # 예측 스크립트 (설정 포함)
├── data/                 # 데이터 디렉토리 (gitignore)
├── checkpoints/         # 모델 체크포인트 (gitignore)
├── logs/                # 학습 로그 (gitignore)
├── outputs/             # 출력 파일 (gitignore)
├── requirements.txt     # 패키지 의존성
├── README.md            # 프로젝트 설명서
└── .gitignore           # Git ignore 파일
```

## 설치

### 1. 저장소 클론
```bash
git clone <repository-url>
cd statefarm_driver_detection
```

### 2. 패키지 설치
```bash
pip install -r requirements.txt
```

## 데이터 준비

1. `data/` 디렉토리에 대회 데이터를 배치합니다.
2. 다음 구조로 데이터를 구성합니다:
   ```
   data/
   ├── imgs/
   │   ├── train/
   │   │   ├── c0/
   │   │   ├── c1/
   │   │   └── ...
   │   └── test/
   ├── driver_imgs_list.csv
   └── sample_submission.csv
   ```

## 사용 방법

### 학습

```bash
python scripts/train.py
```

학습 설정은 `scripts/train.py` 파일 상단에서 수정할 수 있습니다:
- `USE_FOLD`: 사용할 K-Fold 인덱스 (0부터 시작)
- `N_FOLDS`: K-Fold 개수
- `EPOCHS`: 학습 에포크 수
- `BATCH_SIZE`: 배치 크기
- `LEARNING_RATE`: 학습률

### 예측

학습이 완료된 후 예측을 실행합니다:

```bash
python scripts/predict.py
```

예측 결과는 `outputs/submission.csv` 파일로 저장됩니다.

## 모델 구조

- **Backbone**: VGG19-BN (ImageNet 사전 학습)
- **Head**: 3-layer fully connected network
  - 512×7×7 → 4096 → 4096 → 10 (num_classes)
- **Loss**: Multi-class logarithmic loss (대회 평가 방식과 동일)

## 주요 기능

- **K-Fold Cross Validation**: Subject 기반 K-Fold 분할
- **Data Augmentation**: RandomHorizontalFlip, RandomRotation, ColorJitter
- **Checkpoint Saving**: Best model 자동 저장
- **Log Loss**: 대회 평가 방식과 동일한 loss 함수 사용
- **모듈화된 구조**: 코드 재사용성 및 유지보수성 향상

## 설정

### 학습 파라미터 (scripts/train.py)

```python
USE_FOLD = 0          # K-Fold 인덱스
N_FOLDS = 2           # K-Fold 개수
EPOCHS = 20           # 에포크 수
BATCH_SIZE = 32       # 배치 크기
LEARNING_RATE = 0.00001  # 학습률
IMG_SIZE = 480        # 이미지 크기
NUM_CLASSES = 10      # 클래스 수
PRETRAINED = True     # 사전 학습 가중치 사용
```

### 예측 설정 (scripts/predict.py)

```python
NUM_CLASSES = 10      # 클래스 수
BATCH_SIZE = 32      # 배치 크기
IMG_SIZE = 480       # 이미지 크기
CHECKPOINT_DIR = 'checkpoints/'
OUTPUT_DIR = 'outputs/'
```

## 라이선스

이 프로젝트는 교육 및 연구 목적으로 제공됩니다.
