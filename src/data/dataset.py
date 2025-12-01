import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import pandas as pd
import numpy as np
from torchvision import transforms
from torchvision import transforms as v2
from sklearn.model_selection import train_test_split, GroupKFold


class StateFarmDataset(Dataset):
    """State Farm 학습 데이터셋"""
    def __init__(self, data_dir, df, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.class_to_idx = {f'c{i}': i for i in range(10)}
        
        self.images = []
        self.labels = []
        
        for _, row in df.iterrows():
            img_path = os.path.join(data_dir, 'imgs', 'train', row['classname'], row['img'])
            if os.path.exists(img_path):
                self.images.append(img_path)
                self.labels.append(self.class_to_idx[row['classname']])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


class TestDataset(Dataset):
    """State Farm 테스트 데이터셋"""
    def __init__(self, data_dir, img_list, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.images = img_list  # sample_submission 순서대로
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.data_dir, 'imgs', 'test', self.images[idx])
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, self.images[idx]


def get_transforms(img_size=224, mode='train'):

    if mode == 'train':
        train_transform = v2.Compose([
            # 1. 기하학적 변환
            v2.RandomResizedCrop(
                size=img_size,
                scale=(0.85, 1.0), 
                ratio=(0.9, 1.1)   
            ),
            v2.RandomAffine(
                degrees=10,             # 회전 10
                translate=(0.05, 0.05), # 이동 5
                scale=(0.9, 1.1),       # 크기 변환
                shear=5,                # 비틀기 5
            ),
            # 2. 색상 변환 
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
            v2.ToTensor(),
            v2.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            ),
            v2.RandomErasing(
                p=0.5,              
                scale=(0.02, 0.20), # 이미지 면적의 2% ~ 20% 크기 (224px 기준 손/핸드폰 가릴 정도)
                ratio=(0.3, 3.3), 
                value=0,            # 0: 검은색 구멍
            ),
        ])
        return train_transform
        
    else:   # val or test
        val_transform = v2.Compose([
            v2.Resize((img_size, img_size)), 
            v2.ToTensor(),
            v2.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            ),
        ])
        return val_transform


def get_group_kfold_loaders(
    data_dir,
    csv_file,
    batch_size=32,
    img_size=224, # 기본값 224로 변경
    num_workers=4,
    n_splits=5,
    use_fold=0,
):

    # Transform
    train_transform = get_transforms(img_size, mode='train')
    val_transform   = get_transforms(img_size, mode='val')
    
    # 데이터 로드
    df = pd.read_csv(csv_file)
    df = df.reset_index(drop=True)

    groups = df['subject'].values   # subject 기준 그룹
    labels = df['classname'].values  # 형식 맞추기용
    indices = np.arange(len(df))

    gkf = GroupKFold(n_splits=n_splits)

    selected_train_idx = None
    selected_val_idx = None

    for fold_idx, (train_idx, val_idx) in enumerate(
        gkf.split(indices, labels, groups)
    ):
        if fold_idx == use_fold:
            selected_train_idx = train_idx
            selected_val_idx   = val_idx

            train_subjects = set(df.iloc[train_idx]['subject'].unique())
            val_subjects   = set(df.iloc[val_idx]['subject'].unique())
            break

    if selected_train_idx is None:
        raise ValueError(
            f"use_fold={use_fold} 가 n_splits={n_splits} 범위를 벗어났습니다. (0 ~ {n_splits-1})"
        )

    train_df = df.iloc[selected_train_idx].reset_index(drop=True)
    val_df   = df.iloc[selected_val_idx].reset_index(drop=True)

    print(f"[GroupKFold] Final Split -> Train: {len(train_df)} | Val: {len(val_df)}")

    # Dataset & DataLoader
    train_dataset = StateFarmDataset(data_dir, train_df, train_transform)
    val_dataset   = StateFarmDataset(data_dir, val_df,  val_transform)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader
