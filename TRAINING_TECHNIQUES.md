# 학습에 사용된 테크닉 정리

## 1. 모델 아키텍처

### 1.1 Backbone
- **VGG16-BN**: ImageNet 사전 학습된 VGG16 모델 사용
- **Transfer Learning**: `pretrained=True`로 ImageNet 가중치 초기화

### 1.2 Attention Mechanism
- **CBAM (Convolutional Block Attention Module)**: 
  - Channel Attention + Spatial Attention 결합
  - VGG16의 block 3, 4, 5에 CBAM 적용 (기본 설정: `cbam_blocks=(False, False, True, True, True)`)
  - Channel Attention: AvgPool + MaxPool 기반
  - Spatial Attention: 7x7 convolution 기반

### 1.3 Classifier Head
- **3-layer Fully Connected Network**:
  - 512×7×7 → 4096 (ReLU + Dropout)
  - 4096 → 4096 (ReLU + Dropout)
  - 4096 → 10 (num_classes)
- **Adaptive Average Pooling**: 7×7 고정 크기로 변환

---

## 2. 데이터 증강 (Data Augmentation)

### 2.1 Geometric Augmentations
- **RandomHorizontalFlip**: 수평 뒤집기 (p=0.5)
- **RandomRotation**: ±18도 회전
- **RandomResizedCrop**: 
  - Scale: (0.8, 1.2)
  - Ratio: (0.9, 1.1)
- **RandomPerspective**: 원근 변환 (distortion_scale=0.3, p=0.5)

### 2.2 Advanced Augmentations
- **AutoAugment**: ImageNet 정책 사용
- **RandomErasing**: 
  - p=0.5
  - Scale: (0.02, 0.15)
  - Ratio: (0.5, 2.0)
  - Value: 'random'

### 2.3 Normalization
- **ImageNet Normalization**:
  - Mean: (0.485, 0.456, 0.406)
  - Std: (0.229, 0.224, 0.225)

---

## 3. 학습 전략

### 3.1 Loss Function
- **CrossEntropyLoss with Label Smoothing**: 
  - `label_smoothing=0.1`
  - 정규화 효과로 overfitting 방지
- **LogLoss 옵션**: 대회 평가 방식과 동일한 로그 손실 (현재 비활성화)

### 3.2 Optimizer
- **AdamW**: 
  - Learning Rate: 1e-6 (0.000001)
  - Weight Decay: 1e-4 (0.0001)
  - Adam의 개선 버전으로 weight decay 정규화

### 3.3 Learning Rate Scheduling
- **ReduceLROnPlateau**:
  - Mode: 'min' (validation loss 기준)
  - Factor: 0.5 (학습률 절반으로 감소)
  - Patience: 5 epochs (5 epoch 동안 개선 없으면 감소)

### 3.4 Training Configuration
- **Epochs**: 20
- **Batch Size**: 16
- **Image Size**: 224×224
- **Random State**: 42 (재현성 보장)

---

## 4. 정규화 기법

### 4.1 Dropout
- Classifier의 각 FC layer에 Dropout 적용
- Overfitting 방지

### 4.2 Weight Decay
- AdamW optimizer에 L2 정규화 적용 (1e-4)

### 4.3 Label Smoothing
- CrossEntropyLoss에 label_smoothing=0.1 적용
- Hard label을 soft label로 변환하여 일반화 성능 향상

---

## 5. 데이터 분할 전략

### 5.1 Subject-based Split
- **Subject 기반 분할**: 운전자(subject) 단위로 train/val 분할
- **Train/Val 비율**: 80/20
- **Random State**: 42 (고정)
- **Shuffle**: True

### 5.2 DataLoader 설정
- **Train**: shuffle=True, pin_memory=True
- **Validation**: shuffle=False, pin_memory=True
- **Num Workers**: 0

---

## 6. 모델 저장 전략

### 6.1 Best Model Checkpointing
- Validation accuracy가 최고치를 갱신할 때마다 모델 저장
- 파일명: `best_model.pth`
- State dict만 저장 (가벼운 저장)

---

## 7. 평가 및 모니터링

### 7.1 Metrics
- **Train Loss**: CrossEntropy Loss
- **Train Accuracy**: Top-1 Accuracy
- **Validation Loss**: CrossEntropy Loss
- **Validation Accuracy**: Top-1 Accuracy

### 7.2 Training Progress
- Epoch별 실시간 출력
- ETA (Estimated Time of Arrival) 계산 및 표시
- Best model 저장 시 "✓ Best" 표시

---

## 8. 하이퍼파라미터 요약

| 파라미터 | 값 |
|---------|-----|
| Epochs | 20 |
| Batch Size | 16 |
| Learning Rate | 1e-6 |
| Weight Decay | 1e-4 |
| Image Size | 224×224 |
| Label Smoothing | 0.1 |
| Val Ratio | 0.2 |
| Random State | 42 |
| LR Scheduler Factor | 0.5 |
| LR Scheduler Patience | 5 |

---

## 9. 주요 특징

1. **Transfer Learning**: ImageNet 사전 학습 모델 활용
2. **Attention Mechanism**: CBAM으로 중요한 특징 강조
3. **강력한 Data Augmentation**: 다양한 기하학적 변환 + AutoAugment
4. **정규화 다층 방어**: Dropout + Weight Decay + Label Smoothing
5. **Subject-based Split**: 데이터 누수 방지를 위한 운전자 단위 분할
6. **Adaptive Learning Rate**: Validation loss 기반 자동 조정

