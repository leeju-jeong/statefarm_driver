"""
예측 및 제출 파일 생성 스크립트 (K-Fold 앙상블)
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.vgg16 import get_model_vgg16
from src.models.resnet import get_model_resnet50
from src.models.googlenet import get_model_googlenet
from src.data.dataset import TestDataset, get_transforms

# ==================== 설정 ====================
# 데이터 설정
DATA_DIR = '/root/statefarm_driver_detection/data'
SAMPLE_SUBMISSION = '/root/statefarm_driver_detection/data/sample_submission.csv'

# 모델 설정
NUM_CLASSES = 10
BATCH_SIZE = 64
IMG_SIZE = 224
FOLD_NUM = 4  # 사용할 fold 번호

# 경로 설정
CHECKPOINT_DIR = '/root/statefarm_driver_detection/checkpoints_resnet50_kfold'
OUTPUT_DIR = 'outputs/'

# 사용할 fold 모델 (1개만 사용)
MODEL_PATH = os.path.join(CHECKPOINT_DIR, f'resnet50_fold{FOLD_NUM}_best.pth')


if __name__ == '__main__':
    # 디바이스 설정
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    OUTPUT_FILE = os.path.join(OUTPUT_DIR, f'resnet50_submission_fold{FOLD_NUM}.csv')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"Device: {DEVICE}")
    print(f"Model path: {MODEL_PATH}")
    
    # checkpoint 존재 여부 확인
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}\n"
                                f"경로/파일명을 다시 확인하세요.")
    
    # Transform
    test_transform = get_transforms(IMG_SIZE, mode='test')
    
    # sample_submission 읽기 & 테스트 이미지 리스트
    sample_sub = pd.read_csv(SAMPLE_SUBMISSION)
    img_list = sample_sub['img'].tolist()
    print(f"\nTest images: {len(img_list)}")
    
    # 데이터 로더
    test_dataset = TestDataset(DATA_DIR, img_list, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )
    
    # ==================== 모델 로드 ====================
    print(f"\nLoading model from {MODEL_PATH}")
    model = get_model_resnet50(num_classes=NUM_CLASSES, pretrained=False).to(DEVICE)
    
    # 체크포인트 로드 (train_2.py에서 저장한 형식)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        val_acc = checkpoint.get('val_acc', 0.0)
        val_loss = checkpoint.get('val_loss', 0.0)
        print(f"Loaded checkpoint from fold {checkpoint.get('fold', FOLD_NUM)}")
        print(f"Best Val Acc: {val_acc:.4f}, Val Loss: {val_loss:.4f}")
    else:
        # 만약 state_dict만 저장된 경우
        model.load_state_dict(checkpoint)
    
    model.eval()
    print("Model loaded successfully\n")
    
    # ==================== 예측 ====================
    predictions = []
    
    with torch.no_grad():
        for images, names in tqdm(test_loader, desc='Predicting'):
            images = images.to(DEVICE)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            predictions.append(probs.cpu())
    
    # 제출 파일 생성
    predictions = torch.cat(predictions, dim=0).numpy()
    
    # 확률 클리핑: max(min(p, 1-10^-15), 10^-15)
    EPS = 1e-15
    predictions = np.clip(predictions, EPS, 1 - EPS)
    
    # sample_submission에 예측값 덮어쓰기
    for i in range(NUM_CLASSES):
        sample_sub[f'c{i}'] = predictions[:, i]
    
    # 저장
    sample_sub.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅ 예측 완료!")
    print(f"✅ Saved to: {OUTPUT_FILE}")
    print(f"✅ Shape: {sample_sub.shape}")
    print(f"\nFirst few predictions:")
    print(sample_sub.head())