import os
import sys

# 프로젝트 루트 디렉토리로 작업 디렉토리 변경
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.models.resnet import get_model_resnet50
from src.data.dataset import get_group_kfold_loaders

# ==================== 설정 ====================
DATA_DIR    = 'data/'
CSV_FILE    = 'data/driver_imgs_list.csv'

IMG_SIZE    = 224
BATCH_SIZE  = 64
NUM_WORKERS = 8

N_FOLDS     = 5
EPOCHS      = 10
LR          = 9e-5       # Backbone Learning Rate
WEIGHT_DECAY = 1e-3

NUM_CLASSES = 10
DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'

CHECKPOINT_DIR = 'checkpoints_resnet50_kfold'
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def train_one_fold(fold, n_folds):
    print(f"\n========== Fold {fold+1}/{n_folds} 시작 ==========")

    # 1) 데이터 로더: subject 기반 Group K-Fold
    train_loader, val_loader = get_group_kfold_loaders(
        data_dir=DATA_DIR,
        csv_file=CSV_FILE,
        batch_size=BATCH_SIZE,
        img_size=IMG_SIZE,
        num_workers=NUM_WORKERS,
        n_splits=n_folds,
        use_fold=fold,
    )

    # 2) 모델, 손실함수, 옵티마이저, 스케줄러
    model = get_model_resnet50(num_classes=NUM_CLASSES, pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    # [수정] 차등 학습률 적용 (Differential Learning Rate)
    # Head(Classifier/FC)와 Backbone 파라미터 분리
    # 이름에 'classifier'나 'fc'가 포함되면 Head, 아니면 Backbone으로 간주
    head_params = [p for n, p in model.named_parameters() if 'classifier' in n or 'fc' in n]
    backbone_params = [p for n, p in model.named_parameters() if 'classifier' not in n and 'fc' not in n]

    # Adam Optimizer에 그룹별 LR 적용
    optimizer = optim.Adam([
        {'params': backbone_params, 'lr': LR},      # Backbone: 9e-5 (설정값)
        {'params': head_params,     'lr': 1e-3}     # Head: 1e-3 (빠르게 학습)
    ], weight_decay=WEIGHT_DECAY)

    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    best_val_acc = 0.0
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        # ---------- Train ----------
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

        train_loss /= total
        train_acc = correct / total

        # ---------- Validation ----------
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, preds = outputs.max(1)
                total += labels.size(0)
                correct += (preds == labels).sum().item()

        val_loss /= total
        val_acc = correct / total

        scheduler.step()

        # 현재 LR 확인 (Backbone 기준)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"[Fold {fold}][Epoch {epoch+1}/{EPOCHS}] "
              f"LR(Backbone): {current_lr:.2e} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")

        # best model 갱신 시 저장
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss

            ckpt_path = os.path.join(
                CHECKPOINT_DIR,
                f"resnet50_fold{fold}_best.pth",
            )
            torch.save({
                'fold': fold,
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'val_loss': best_val_loss,
            }, ckpt_path)
            print(f"  -> Best model 갱신, 저장: {ckpt_path}")

    print(f"===> Fold {fold} Best Val Acc: {best_val_acc:.4f}, Loss: {best_val_loss:.4f}")
    return best_val_acc, best_val_loss


def main():
    fold_val_accs = []
    fold_val_losses = []

    for fold in range(N_FOLDS):
        acc, loss = train_one_fold(fold, N_FOLDS)
        fold_val_accs.append(acc)
        fold_val_losses.append(loss)

    print("\n========== K-Fold 결과 요약 ==========")
    for i, (acc, loss) in enumerate(zip(fold_val_accs, fold_val_losses)):
        print(f"Fold {i}: Val Acc = {acc:.4f}, Val Loss = {loss:.4f}")

    mean_acc = sum(fold_val_accs) / len(fold_val_accs)
    mean_loss = sum(fold_val_losses) / len(fold_val_losses)
    print(f"Mean Val Acc:  {mean_acc:.4f}")
    print(f"Mean Val Loss: {mean_loss:.4f}")


if __name__ == "__main__":
    main()