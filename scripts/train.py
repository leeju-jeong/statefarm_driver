"""
모델 학습 스크립트
"""
import sys
import os

# 프로젝트 루트 디렉토리로 작업 디렉토리 변경
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from datetime import datetime, timedelta
import time

from src.models import get_model_vgg19
from src.data import get_kfold_loaders
# from src.utils.loss import LogLoss

# ==================== 설정 ====================
# 데이터 설정
DATA_DIR = 'data/'
CSV_FILE = 'data/driver_imgs_list.csv'

# 학습 설정
EPOCHS = 10
BATCH_SIZE =64
LEARNING_RATE = 0.000001
IMG_SIZE = 224
RANDOM_STATE = 42  # 랜덤 시드
VAL_RATIO = 0.2    # validation 비율

# 모델 설정
NUM_CLASSES = 10
PRETRAINED = True

# 경로 설정
CHECKPOINT_DIR = 'checkpoints/'
LOG_DIR = 'logs/'

# 기타 설정
USE_LOG_LOSS = False  # True: LogLoss, False: CrossEntropyLoss


def train_epoch(model, loader, criterion, optimizer, device):
    """한 epoch 학습"""
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    
    return total_loss / len(loader), 100 * correct / total


def validate(model, loader, criterion, device):
    """검증"""
    model.eval()
    total_loss, correct, total = 0, 0, 0
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    
    return total_loss / len(loader), 100 * correct / total


if __name__ == '__main__':
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    print(f"\n\n========== Training ==========")
    print(f"Device: {DEVICE} | Batch: {BATCH_SIZE} | LR: {LEARNING_RATE}")
    sys.stdout.flush()

    train_loader, val_loader = get_kfold_loaders(
        data_dir=DATA_DIR,
        csv_file=CSV_FILE,
        batch_size=BATCH_SIZE,
        img_size=IMG_SIZE,
        random_state=RANDOM_STATE,
        val_ratio=VAL_RATIO
    )

    model = get_model_vgg19(num_classes=NUM_CLASSES, pretrained=PRETRAINED).to(DEVICE)

    if USE_LOG_LOSS:
        criterion = LogLoss(eps=1e-15)
    else:
        criterion = nn.CrossEntropyLoss(
            label_smoothing=0.1    ######
        )

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_acc = 0
    epoch_times = []
    start_time = time.time()

    print(f"\n{'='*90}")
    print(f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12} {'Status':<10} {'ETA':<20}")
    print(f"{'='*90}")

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)

        scheduler.step(val_loss)

        status = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
            torch.save(model.state_dict(), ckpt_path)
            status = "✓ Best"

        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)

        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        remaining_epochs = EPOCHS - epoch
        remaining_time = avg_epoch_time * remaining_epochs
        estimated_completion = datetime.now() + timedelta(seconds=remaining_time)
        eta_str = f"{estimated_completion.strftime('%H:%M:%S')} ({int(remaining_time//3600)}h {int((remaining_time%3600)//60)}m)"

        print(f"{epoch:<8} {train_loss:<12.4f} {train_acc:<12.2f} {val_loss:<12.4f} {val_acc:<12.2f} {status:<10} {eta_str:<20}")
        sys.stdout.flush()

    total_time = time.time() - start_time
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)

    print(f"{'='*90}")
    print(f"\nTraining completed!")
    print(f"Best Val Acc: {best_val_acc:.2f}%")
    print(f"Total Time: {hours}h {minutes}m {seconds}s")
    print(f"Average Time per Epoch: {sum(epoch_times)/len(epoch_times):.2f}s")
    sys.stdout.flush()