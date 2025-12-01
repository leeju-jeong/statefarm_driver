# State Farm Driver Detection

State Farm Distracted Driver Detection 대회를 위한 딥러닝 모델 구현 프로젝트입니다.

## 프로젝트 개요

운전 중 주의 산만 행동을 10개 클래스로 분류하는 이미지 분류 프로젝트입니다.
- **클래스 수**: 10개 (c0~c9)
- **평가 지표**: Multi-class Logarithmic Loss
- **데이터 분할**: Subject 기반 Group K-Fold Cross Validation

## 프로젝트 구조

```
statefarm_driver_detection/
├── src/
│   ├── models/              # 모델 정의
│   │   ├── vgg16.py        # VGG16 with Concat Pooling
│   │   ├── vgg19.py        # VGG19 with CBAM
│   │   ├── resnet.py       # ResNet50 with Multi-Scale Head
│   │   ├── googlenet.py    # GoogLeNet with Concat Pooling
│   │   ├── mobilenet.py    # MobileNetV2
│   │   └── cbam.py         # CBAM attention 모듈
│   ├── data/
│   │   └── dataset.py      # 데이터셋 및 Group K-Fold 로더
│   └── visualization/      # 시각화 유틸리티
├── scripts/
│   ├── train_resnet50.py   # ResNet50 학습 스크립트
│   ├── train_vgg.py        # VGG 학습 스크립트
│   ├── predict_fold.py     # K-Fold 앙상블 예측
│   ├── predict_1.py        # 단일 모델 예측
│   ├── visualize_gradcam.py # GradCAM 시각화
│   └── visualize_augmentation.py # 데이터 증강 시각화
├── data/                    # 데이터 디렉토리
├── checkpoints_*/          # 모델 체크포인트
├── outputs/                # 예측 결과
├── requirements.txt        # 패키지 의존성
└── README.md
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

### 3. 데이터 준비
`data/` 디렉토리에 대회 데이터를 배치합니다:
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

#### ResNet50 학습 (5-Fold)
```bash
python scripts/train_resnet50.py
```

#### VGG 학습
```bash
python scripts/train_vgg.py
```

학습 설정은 각 스크립트 파일 상단에서 수정할 수 있습니다:
- `N_FOLDS`: K-Fold 개수 (기본값: 5)
- `EPOCHS`: 학습 에포크 수
- `BATCH_SIZE`: 배치 크기
- `LR`: 학습률
- `WEIGHT_DECAY`: Weight decay
- `IMG_SIZE`: 이미지 크기 (기본값: 224)

### 예측

#### K-Fold 앙상블 예측 (권장)
```bash
python scripts/predict_fold.py
```
5개 fold 모델의 예측을 평균하여 최종 결과를 생성합니다.

#### 단일 모델 예측
```bash
python scripts/predict_1.py
```
특정 fold 모델 하나만 사용하여 예측합니다.

예측 결과는 `outputs/` 디렉토리에 저장됩니다.

### 시각화

#### 데이터 증강 시각화
```bash
python scripts/visualize_augmentation.py
```

#### GradCAM 시각화
```bash
python scripts/visualize_gradcam.py
```
모델의 attention map을 시각화합니다. 클래스별로 개별 이미지 파일이 저장됩니다.

## 모델 구조

### 지원 모델

1. **VGG16/VGG19**
   - Backbone: VGG16/VGG19 (ImageNet pretrained)
   - Head: Concat Pooling (Avg + Max) + 2-layer FC
   - 특징: Block 단위로 구조화

2. **ResNet50**
   - Backbone: ResNet50 (ImageNet pretrained)
   - Head: Multi-Scale Head (Layer3 + Layer4 concat)
   - 특징: Multi-scale feature fusion

3. **GoogLeNet**
   - Backbone: GoogLeNet (ImageNet pretrained)
   - Head: Concat Pooling + 2-layer FC
   - 특징: Inception 모듈 활용

4. **MobileNetV2**
   - Backbone: MobileNetV2 (ImageNet pretrained)
   - 특징: 경량 모델

### 공통 Head 구조

대부분의 모델은 다음 구조의 커스텀 head를 사용합니다:
- Concat Pooling: AdaptiveAvgPool2d + AdaptiveMaxPool2d
- BatchNorm + Dropout(0.5)
- Linear(concat_features → 512)
- BatchNorm + Dropout(0.5)
- Linear(512 → num_classes)

## 주요 기능

### 1. Group K-Fold Cross Validation
- Subject 기반 데이터 분할로 데이터 누수 방지
- 각 subject의 모든 이미지가 동일한 fold에 배정

### 2. 데이터 증강
- RandomResizedCrop (scale: 0.85-1.0, ratio: 0.9-1.1)
- RandomAffine (rotation, translation, scale, shear)
- ColorJitter (brightness, contrast, saturation, hue)
- RandomErasing

### 3. 앙상블 예측
- 5개 fold 모델의 예측 확률 평균
- 확률 클리핑 (1e-15 ~ 1-1e-15)

### 4. 모델 해석성
- GradCAM을 통한 attention map 시각화
- 클래스별 attention 패턴 분석

## 설정 예시

### 학습 설정 (train_resnet50.py)
```python
N_FOLDS = 5
EPOCHS = 10
BATCH_SIZE = 64
LR = 7e-5
WEIGHT_DECAY = 1e-3
IMG_SIZE = 224
NUM_CLASSES = 10
```

### 예측 설정 (predict_fold.py)
```python
N_FOLDS = 5
BATCH_SIZE = 64
IMG_SIZE = 224
CHECKPOINT_DIR = 'checkpoints_resnet50_kfold'
```

## 체크포인트 구조

학습된 모델은 다음 형식으로 저장됩니다:
```
checkpoints_resnet50_kfold/
├── resnet50_fold0_best.pth
├── resnet50_fold1_best.pth
├── resnet50_fold2_best.pth
├── resnet50_fold3_best.pth
└── resnet50_fold4_best.pth
```

각 체크포인트는 다음 정보를 포함합니다:
- `model_state_dict`: 모델 가중치
- `val_acc`: 최고 검증 정확도
- `val_loss`: 최고 검증 손실
- `fold`: fold 번호
- `epoch`: 에포크 번호

## 요구사항

- Python >= 3.8
- PyTorch >= 1.10.0
- torchvision >= 0.11.0
- 기타 패키지는 `requirements.txt` 참조

## 라이선스

이 프로젝트는 교육 및 연구 목적으로 제공됩니다.
