"""
예측 및 제출 파일 생성 스크립트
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

from src.models import get_model
from src.data.dataset import TestDataset, get_transforms

# ==================== 설정 ====================
# 데이터 설정
DATA_DIR = '/root/statefarm_driver_detection/data'
SAMPLE_SUBMISSION = '/root/statefarm_driver_detection/data/sample_submission.csv'

# 모델 설정
NUM_CLASSES = 10
BATCH_SIZE = 16
IMG_SIZE = 480

# 경로 설정
CHECKPOINT_DIR = '/root/statefarm_driver_detection/checkpoints/'
OUTPUT_DIR = 'outputs/'


if __name__ == '__main__':
    # 디바이스 설정
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 경로 설정
    MODEL_PATH = os.path.join(CHECKPOINT_DIR, 'vgg16_best_model.pth')
    OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'submission.csv')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"Device: {DEVICE}")
    
    # Transform
    test_transform = get_transforms(IMG_SIZE, mode='test')
    
    # sample_submission 읽기
    sample_sub = pd.read_csv(SAMPLE_SUBMISSION)
    img_list = sample_sub['img'].tolist()
    
    print(f"Test images: {len(img_list)}")
    
    # 데이터 로더
    test_dataset = TestDataset(DATA_DIR, img_list, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # 모델 로드
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}\nPlease train the model first using scripts/train.py")
    
    model = get_model(num_classes=NUM_CLASSES, pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    
    print("Model loaded\n")
    
    # 예측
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
    print(f"\n✅ Saved to: {OUTPUT_FILE}")
    print(f"Shape: {sample_sub.shape}")
    print(f"\nFirst few predictions:")
    print(sample_sub.head())

