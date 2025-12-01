"""
Augmentation 시각화 스크립트
dataset.py의 각 augmentation을 개별적으로 적용하여 시각화
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms as v2
import pandas as pd

# 데이터 경로
DATA_DIR = 'data/'
CSV_FILE = 'data/driver_imgs_list.csv'
IMG_SIZE = 224

def denormalize(tensor, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """정규화된 텐서를 원래 이미지로 복원"""
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return tensor * std + mean

def tensor_to_image(tensor):
    """텐서를 PIL Image로 변환"""
    if tensor.dim() == 4:
        tensor = tensor[0]
    tensor = denormalize(tensor)
    tensor = torch.clamp(tensor, 0, 1)
    array = tensor.permute(1, 2, 0).cpu().numpy()
    array = (array * 255).astype(np.uint8)
    return Image.fromarray(array)

def get_sample_image(data_dir, csv_file):
    """샘플 이미지 1개 로드"""
    df = pd.read_csv(csv_file)
    for _, row in df.iterrows():
        img_path = os.path.join(data_dir, 'imgs', 'train', row['classname'], row['img'])
        if os.path.exists(img_path):
            return Image.open(img_path).convert('RGB'), row['classname']
    raise FileNotFoundError("No image found")

def visualize_augmentations():
    """각 augmentation을 개별적으로 시각화"""
    # 샘플 이미지 로드
    img, classname = get_sample_image(DATA_DIR, CSV_FILE)
    print(f"Using image from class: {classname}")
    
    # 원본 이미지 리사이즈 (비교용)
    original = img.resize((IMG_SIZE, IMG_SIZE))
    
    # 각 augmentation 정의
    augmentations = {
        'Original': v2.Compose([v2.Resize((IMG_SIZE, IMG_SIZE))]),
        
        '1. RandomResizedCrop': v2.Compose([
            v2.RandomResizedCrop(size=IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        ]),
        
        '2. RandomAffine': v2.Compose([
            v2.Resize((IMG_SIZE, IMG_SIZE)),
            v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), shear=5),
        ]),
        
        '3. ColorJitter': v2.Compose([
            v2.Resize((IMG_SIZE, IMG_SIZE)),
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        ]),
        
        '4. RandomErasing': v2.Compose([
            v2.Resize((IMG_SIZE, IMG_SIZE)),
            v2.ToTensor(),
            v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            v2.RandomErasing(p=1.0, scale=(0.02, 0.20), ratio=(0.3, 3.3), value=0),
        ]),
        
        '5. Full Pipeline': v2.Compose([
            v2.RandomResizedCrop(size=IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), shear=5),
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
            v2.ToTensor(),
            v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            v2.RandomErasing(p=0.5, scale=(0.02, 0.20), ratio=(0.3, 3.3), value=0),
        ]),
    }
    
    # 시각화
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, (name, transform) in enumerate(augmentations.items()):
        ax = axes[idx]
        
        # Augmentation 적용
        if 'ToTensor' in str(transform) or 'Normalize' in str(transform):
            # 텐서로 변환된 경우
            transformed = transform(img)
            if isinstance(transformed, torch.Tensor):
                result_img = tensor_to_image(transformed)
            else:
                result_img = transformed
        else:
            # PIL Image로 반환되는 경우
            result_img = transform(img)
        
        ax.imshow(result_img)
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.axis('off')
    
    plt.tight_layout()
    output_path = 'augmentation_visualization.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Augmentation 시각화 저장: {output_path}")
    plt.show()

def visualize_multiple_samples():
    """동일한 augmentation을 여러 번 적용하여 변형 다양성 확인"""
    img, classname = get_sample_image(DATA_DIR, CSV_FILE)
    
    # Full pipeline transform
    transform = v2.Compose([
        v2.RandomResizedCrop(size=IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
        v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1), shear=5),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        v2.ToTensor(),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        v2.RandomErasing(p=0.5, scale=(0.02, 0.20), ratio=(0.3, 3.3), value=0),
    ])
    
    # 원본
    original = img.resize((IMG_SIZE, IMG_SIZE))
    
    # 8개의 변형 생성
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.flatten()
    
    axes[0].imshow(original)
    axes[0].set_title('Original', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    for i in range(1, 9):
        transformed = transform(img)
        result_img = tensor_to_image(transformed)
        axes[i].imshow(result_img)
        axes[i].set_title(f'Augmented {i}', fontsize=10)
        axes[i].axis('off')
    
    plt.tight_layout()
    output_path = 'augmentation_multiple_samples.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ Multiple samples 시각화 저장: {output_path}")
    plt.show()

if __name__ == '__main__':
    print("=" * 60)
    print("Augmentation 시각화 시작")
    print("=" * 60)
    
    # 1. 각 augmentation 개별 시각화
    print("\n1. 각 augmentation 개별 시각화...")
    visualize_augmentations()
    
    # 2. 동일한 augmentation의 다양한 변형 시각화
    print("\n2. 동일한 augmentation의 다양한 변형 시각화...")
    visualize_multiple_samples()
    
    print("\n" + "=" * 60)
    print("시각화 완료!")
    print("=" * 60)



